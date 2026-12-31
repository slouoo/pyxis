"""Reproducible Graph GA (Jensen, 2019) baseline on the 5 classic GEAM/MOOD benchmarks.

Uses the official Jensen (2019) molecular graph crossover and mutation operators from
`GEAM-source/utils_ga/{crossover,mutate,ga}.py`, seeded from `GEAM-source/data/zinc250k.csv`,
and evaluated under the exact same QVina02 receptors, boxes, and 3,000-molecule pool budget
as StereoLinkGPT.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger

from benchmarks.baselines.common_dock import ParallelQVinaScorer
from pyxis.config import BENCHMARK5_TARGETS, SERVER_FRAGMENT_MORL

RDLogger.DisableLog("rdApp.*")

GEAM_SOURCE = SERVER_FRAGMENT_MORL.parent / "GEAM-source"
if os.environ.get("PYXIS_GEAM_SOURCE"):
    GEAM_SOURCE = Path(os.environ["PYXIS_GEAM_SOURCE"])
elif not GEAM_SOURCE.is_dir():
    GEAM_SOURCE = Path(os.environ.get("PYXIS_GEAM_SOURCE", "./data/GEAM-source")).resolve()


def load_zinc_smiles(zinc_csv: Path, max_rows: int = 50000) -> list[str]:
    smis: list[str] = []
    with zinc_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            s = (row.get("smiles") or "").strip()
            if s:
                smis.append(s)
            if len(smis) >= max_rows:
                break
    return smis


def run_graph_ga_target(
    target: str,
    output_root: Path,
    seed: int = 42,
    success_target: int = 3000,
    population_size: int = 100,
    offspring_per_gen: int = 128,
    mutation_rate: float = 0.1,
    workers: int = 32,
) -> Path:
    run_dir = output_root / "runs" / "graph_ga" / target / f"seed{seed}"
    ev_dir = run_dir / "evaluation"
    summary_path = ev_dir / "summary.json"
    scores_path = ev_dir / "scores.jsonl"
    if summary_path.exists() and scores_path.exists():
        print(f"[GraphGA] Skip already completed: {target}/seed{seed}", flush=True)
        return scores_path

    ev_dir.mkdir(parents=True, exist_ok=True)
    if str(GEAM_SOURCE) not in sys.path:
        sys.path.insert(0, str(GEAM_SOURCE))
    import utils_ga.ga as ga_ops

    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    zinc_smis = load_zinc_smiles(GEAM_SOURCE / "data" / "zinc250k.csv", max_rows=50000)
    rng = random.Random(seed)
    init_smis = rng.sample(zinc_smis, population_size)

    scorer = ParallelQVinaScorer(target=target, workers=workers, docking_cpu=1, docking_seed=seed)
    seen_success: set[str] = set()
    accepted_rows: list[dict[str, Any]] = []
    pop_mols: list[Chem.Mol] = []
    pop_scores: list[float] = []
    pop_smis: list[str] = []

    try:
        # Generation 0: dock initial ZINC250k population
        init_recs = scorer.score_batch(init_smis)
        for rec in init_recs:
            if rec["status"] == "ok" and rec["smiles"] and rec["smiles"] not in seen_success:
                seen_success.add(rec["smiles"])
                rec_out = dict(rec)
                rec_out["success_index"] = len(accepted_rows) + 1
                rec_out["generation"] = 0
                accepted_rows.append(rec_out)
                m = Chem.MolFromSmiles(rec["smiles"])
                if m is not None:
                    pop_mols.append(m)
                    pop_scores.append(max(1e-6, float(rec["search_reward"])))
                    pop_smis.append(rec["smiles"])

        gen = 0
        while len(accepted_rows) < success_target:
            gen += 1
            need = min(offspring_per_gen, max(32, success_target - len(accepted_rows) + 16))
            cand_smis: list[str] = []
            cand_set: set[str] = set()
            attempts = 0
            max_attempts = need * 18

            while len(cand_smis) < need and attempts < max_attempts:
                attempts += 1
                try:
                    child = ga_ops.reproduce(pop_mols, pop_scores, mutation_rate)
                    if child is None:
                        continue
                    Chem.SanitizeMol(child)
                    ha = child.GetNumHeavyAtoms()
                    if ha < 8 or ha > 60:
                        continue
                    smi = Chem.MolToSmiles(child, canonical=True, isomericSmiles=True)
                    if smi not in seen_success and smi not in cand_set:
                        cand_set.add(smi)
                        cand_smis.append(smi)
                except Exception:
                    continue

            # Small random ZINC immigration if GA struggled to produce enough unseen children
            while len(cand_smis) < need:
                s = rng.choice(zinc_smis)
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                if cs not in seen_success and cs not in cand_set:
                    cand_set.add(cs)
                    cand_smis.append(cs)

            recs = scorer.score_batch(cand_smis)
            for rec in recs:
                if rec["status"] == "ok" and rec["smiles"] and rec["smiles"] not in seen_success:
                    seen_success.add(rec["smiles"])
                    rec_out = dict(rec)
                    rec_out["success_index"] = len(accepted_rows) + 1
                    rec_out["generation"] = gen
                    accepted_rows.append(rec_out)
                    m = Chem.MolFromSmiles(rec["smiles"])
                    if m is not None:
                        pop_mols.append(m)
                        pop_scores.append(max(1e-6, float(rec["search_reward"])))
                        pop_smis.append(rec["smiles"])
                    if len(accepted_rows) >= success_target:
                        break

            # Elitist survival selection (keep top `population_size` unique molecules)
            order = np.argsort(pop_scores)[::-1]
            new_mols, new_scores, new_smis = [], [], []
            kept = set()
            for idx in order:
                s = pop_smis[idx]
                if s in kept:
                    continue
                kept.add(s)
                new_mols.append(pop_mols[idx])
                new_scores.append(pop_scores[idx])
                new_smis.append(s)
                if len(new_mols) >= population_size:
                    break
            pop_mols, pop_scores, pop_smis = new_mols, new_scores, new_smis

            if gen % 5 == 0 or len(accepted_rows) >= success_target:
                mean_top = float(np.mean(pop_scores[:20])) if pop_scores else 0.0
                print(
                    f"[GraphGA/{target}] gen={gen:03d} | unique={len(accepted_rows)}/{success_target} "
                    f"| calls={scorer.docking_calls} | top20_rew={mean_top:.3f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )

        with scores_path.open("w", encoding="utf-8") as f:
            for row in accepted_rows[:success_target]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "status": "completed",
            "arm": "graph_ga",
            "target": target,
            "seed": seed,
            "elapsed_s": round(time.time() - t0, 2),
            "generations": gen,
            "population_size": population_size,
            "mutation_rate": mutation_rate,
            "stats": {
                "docking_calls": scorer.docking_calls,
                "docking_successes": len(accepted_rows[:success_target]),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[GraphGA/{target}] DONE in {summary['elapsed_s']}s -> {scores_path}", flush=True)
    finally:
        scorer.close()

    return scores_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Graph GA on Benchmark5 (default) or Extra10 targets.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--offspring-per-gen", type=int, default=128)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    for target in args.targets:
        run_graph_ga_target(
            target=target,
            output_root=args.output_root,
            seed=args.seed,
            success_target=args.success_target,
            population_size=args.population_size,
            offspring_per_gen=args.offspring_per_gen,
            mutation_rate=args.mutation_rate,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
