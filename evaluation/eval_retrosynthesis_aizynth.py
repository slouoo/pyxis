"""Parallel AiZynthFinder retrosynthesis + BRICS building-block audit across Top-500 hits of 6 models.

Evaluates two cohorts per model (pooled 3 seeds 42/43/44, Top-100 lowest-DS unique hits per target x 5 targets):
  1. Top-500 Standard Hits (DS < active_median, QED > 0.50, SA < 5.00)
  2. Top-500 Strict Hits   (DS < active_median, QED > 0.70, SA < 3.00)

Deduplicates canonical SMILES across cohorts/models before running AiZynthFinder so every unique molecule
is solved once across a multiprocessing CPU pool, then aggregates % Solved, Mean Reaction Steps,
SA-stratified % Solved, and BRICS-to-ZINC-stock mechanistic alignment.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors

RDLogger.DisableLog("rdApp.*")

BENCHMARK5_TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
BENCHMARK5_ACTIVE_MEDIANS = {
    "parp1": -10.0,
    "fa7": -8.5,
    "5ht1b": -8.7845,
    "braf": -10.3,
    "jak2": -9.1,
}
DEFAULT_ARMS = (
    "part1_v23_feasible_gated",
    "genmol",
    "graph_ga",
    "hiervae",
    "geam",
    "graph_grpo",
)
MODEL_LABELS = {
    "part1_v23_feasible_gated": "Pyxis",
    "genmol": "GenMol",
    "graph_ga": "Graph GA",
    "hiervae": "HierVAE",
    "geam": "GEAM",
    "graph_grpo": "Graph-GRPO",
}

_DUMMY_RE = re.compile(r"\[\d+\*\]")
_FINDER = None
_AIZYNTH_MOL_CLS = None


def _load_scores(scores_jsonl: Path, limit: int = 3000) -> list[dict[str, Any]]:
    rows = []
    with scores_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok" or not r.get("smiles"):
                continue
            try:
                ds = float(r["docking_affinity"])
                qed = float(r["qed"])
                sa = float(r["sa_raw"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if -30.0 <= ds <= 50.0 and 0.0 <= qed <= 1.001 and 0.0 <= sa <= 10.5:
                rows.append(r)
    rows.sort(key=lambda x: int(x.get("success_index") or 10**9))
    return rows[:limit]


def _canon(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(m), canonical=True, isomericSmiles=False)


def _select_cohorts(
    runs_dir: Path,
    arms: list[str],
    seeds: list[int],
    per_target_k: int,
) -> pd.DataFrame:
    records = []
    for arm in arms:
        for target in BENCHMARK5_TARGETS:
            med = BENCHMARK5_ACTIVE_MEDIANS[target]
            best_by_canon: dict[str, dict[str, Any]] = {}
            for seed in seeds:
                sp = runs_dir / arm / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
                if not sp.is_file():
                    continue
                for r in _load_scores(sp, limit=3000):
                    csmi = _canon(str(r["smiles"]))
                    if not csmi:
                        continue
                    ds = float(r["docking_affinity"])
                    qed = float(r["qed"])
                    sa = float(r["sa_raw"])
                    prev = best_by_canon.get(csmi)
                    if prev is None or ds < prev["ds"]:
                        best_by_canon[csmi] = {
                            "arm": arm,
                            "model": MODEL_LABELS.get(arm, arm),
                            "target": target,
                            "seed": seed,
                            "canon_smiles": csmi,
                            "ds": ds,
                            "qed": qed,
                            "sa": sa,
                        }
            pool = list(best_by_canon.values())
            std_hits = sorted(
                [x for x in pool if x["ds"] < med and x["qed"] > 0.50 and x["sa"] < 5.00],
                key=lambda x: (x["ds"], x["sa"], -x["qed"], x["canon_smiles"]),
            )[:per_target_k]
            str_hits = sorted(
                [x for x in pool if x["ds"] < med and x["qed"] > 0.70 and x["sa"] < 3.00],
                key=lambda x: (x["ds"], x["sa"], -x["qed"], x["canon_smiles"]),
            )[:per_target_k]
            for cohort, items in (("std_top500", std_hits), ("strict_top500", str_hits)):
                for rank, item in enumerate(items, 1):
                    records.append({"cohort": cohort, "rank": rank, **item})
    return pd.DataFrame(records)


def _brics_features(csmi: str, stock_obj: Any, mol_cls: Any) -> dict[str, Any]:
    m = Chem.MolFromSmiles(csmi)
    if m is None:
        return {
            "mw": np.nan, "n_brics_bonds": 0, "n_nonring_single_bonds": 0,
            "brics_bond_ratio": 0.0, "n_brics_frags": 0, "brics_frags_in_stock_pct": np.nan,
            "brics_all_frags_in_stock": False,
        }
    mw = float(Descriptors.MolWt(m))
    brics_bonds = list(BRICS.FindBRICSBonds(m))
    n_nonring_single = sum(
        1 for b in m.GetBonds()
        if (not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE
    )
    in_stock = 0
    valid_frags = 0
    for fr in BRICS.BRICSDecompose(m):
        fm = None
        try:
            raw_m = Chem.MolFromSmiles(fr)
            if raw_m is not None:
                rw = Chem.RWMol(raw_m)
                for a in rw.GetAtoms():
                    if a.GetAtomicNum() == 0:
                        a.SetAtomicNum(1)
                        a.SetIsotope(0)
                fm = rw.GetMol()
                Chem.SanitizeMol(fm)
                fm = Chem.RemoveHs(fm)
        except Exception:
            fm = None
        if fm is None:
            clean_smi = _DUMMY_RE.sub("", fr).replace("()", "")
            fm = Chem.MolFromSmiles(clean_smi)
        if fm is None or fm.GetNumHeavyAtoms() == 0:
            continue
        valid_frags += 1
        if stock_obj is None:
            continue
        try:
            is_in_stock = mol_cls(rd_mol=fm) in stock_obj
        except Exception:
            try:
                is_in_stock = mol_cls(smiles=Chem.MolToSmiles(fm)) in stock_obj
            except Exception:
                continue
        if is_in_stock:
            in_stock += 1
    return {
        "mw": mw,
        "n_brics_bonds": len(brics_bonds),
        "n_nonring_single_bonds": n_nonring_single,
        "brics_bond_ratio": float(len(brics_bonds) / max(n_nonring_single, 1)),
        "n_brics_frags": valid_frags,
        "brics_frags_in_stock_pct": (100.0 * in_stock / valid_frags) if (valid_frags > 0 and stock_obj is not None) else np.nan,
        "brics_all_frags_in_stock": bool(valid_frags > 0 and in_stock == valid_frags),
    }


def _init_worker(config_path: str, time_limit: int, iteration_limit: int) -> None:
    global _FINDER, _AIZYNTH_MOL_CLS
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from aizynthfinder.aizynthfinder import AiZynthFinder
    from aizynthfinder.chem import Molecule

    finder = AiZynthFinder(configfile=config_path)
    finder.config.search.time_limit = time_limit
    finder.config.search.iteration_limit = iteration_limit
    finder.stock.select("zinc")
    finder.expansion_policy.select("uspto")
    if "uspto" in finder.filter_policy.items:
        finder.filter_policy.select("uspto")
    _FINDER = finder
    _AIZYNTH_MOL_CLS = Molecule


def _solve_chunk(
    smiles_list: list[str],
    cached_rows: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    global _FINDER, _AIZYNTH_MOL_CLS
    out = []
    for csmi in smiles_list:
        t0 = time.time()
        bf = _brics_features(csmi, _FINDER.stock, _AIZYNTH_MOL_CLS)
        if cached_rows and csmi in cached_rows:
            out.append({**cached_rows[csmi], **bf})
            continue
        try:
            _FINDER.target_smiles = csmi
            _FINDER.tree_search()
            _FINDER.build_routes()
            stats = _FINDER.extract_statistics()
            is_solved = bool(stats.get("is_solved", False))
            n_steps = float(stats.get("number_of_steps", np.nan))
            n_precursors = float(stats.get("number_of_precursors", np.nan))
            n_in_stock = float(stats.get("number_of_precursors_in_stock", np.nan))
            top_score = float(stats.get("top_score", np.nan))
            n_routes = int(stats.get("number_of_routes", 0))
            in_stock_root = bool(stats.get("in_stock", False))
            err = ""
        except Exception as exc:
            is_solved = False
            n_steps = np.nan
            n_precursors = np.nan
            n_in_stock = np.nan
            top_score = np.nan
            n_routes = 0
            in_stock_root = False
            err = repr(exc)
        out.append({
            "canon_smiles": csmi,
            "is_solved": is_solved,
            "in_stock_root": in_stock_root,
            "n_steps": n_steps,
            "n_precursors": n_precursors,
            "n_precursors_in_stock": n_in_stock,
            "pct_precursors_in_stock": (100.0 * n_in_stock / n_precursors) if (n_precursors and n_precursors > 0) else np.nan,
            "top_score": top_score,
            "n_routes": n_routes,
            "search_time_s": round(time.time() - t0, 2),
            "error": err,
            **bf,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--aizynth-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--per-target-k", type=int, default=100)
    parser.add_argument("--time-limit", type=int, default=45)
    parser.add_argument("--iteration-limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--chunk-size", type=int, default=12)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    cohort_df = _select_cohorts(args.runs_dir, args.arms, args.seeds, args.per_target_k)
    cohort_df.to_csv(args.out_dir / "selected_cohorts_raw.csv", index=False)

    unique_smis = sorted(cohort_df["canon_smiles"].unique().tolist())
    print(f"[AiZynth] Selected {len(cohort_df)} cohort entries -> {len(unique_smis)} unique SMILES across {len(args.arms)} models.", flush=True)

    # Resume support if partial cache exists
    cache_path = args.out_dir / "aizynth_unique_results.csv"
    done_map: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        prev_df = pd.read_csv(cache_path)
        for row in prev_df.to_dict(orient="records"):
            done_map[str(row["canon_smiles"])] = row
        print(f"[AiZynth] Loaded {len(done_map)} cached unique SMILES.", flush=True)

    # Older checkpoints have route statistics but need fresh BRICS stock measurements.
    todo = [
        s for s in unique_smis
        if s not in done_map or pd.isna(done_map[s].get("brics_all_frags_in_stock"))
    ]
    if todo:
        chunks = [todo[i : i + args.chunk_size] for i in range(0, len(todo), args.chunk_size)]
        print(f"[AiZynth] Dispatching {len(todo)} SMILES in {len(chunks)} chunks across {args.workers} workers...", flush=True)
        completed = 0
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(chunks)),
            initializer=_init_worker,
            initargs=(str(args.aizynth_config), args.time_limit, args.iteration_limit),
        ) as pool:
            futs = [
                pool.submit(_solve_chunk, ch, {s: done_map[s] for s in ch if s in done_map})
                for ch in chunks
            ]
            for fut in as_completed(futs):
                res_list = fut.result()
                for rec in res_list:
                    done_map[rec["canon_smiles"]] = rec
                completed += len(res_list)
                if completed % 240 < args.chunk_size or completed == len(todo):
                    solved_so_far = sum(1 for r in done_map.values() if r["is_solved"])
                    print(
                        f"  [Progress] {completed}/{len(todo)} done | total_solved={solved_so_far}/{len(done_map)} "
                        f"({100.0 * solved_so_far / max(len(done_map), 1):.1f}%) | elapsed={time.time() - t_start:.0f}s",
                        flush=True,
                    )
                if completed % 480 < args.chunk_size or completed == len(todo):
                    pd.DataFrame(list(done_map.values())).to_csv(cache_path, index=False)

    res_df = pd.DataFrame(list(done_map.values()))
    merged = cohort_df.merge(res_df, on="canon_smiles", how="left")
    merged.to_csv(args.out_dir / "retrosynthesis_all_molecules.csv", index=False)

    # 1. Main summary by (cohort, arm)
    sum_rows = []
    for cohort in ("std_top500", "strict_top500"):
        sub_c = merged[merged["cohort"] == cohort]
        for arm in args.arms:
            g = sub_c[sub_c["arm"] == arm]
            if g.empty:
                continue
            solved = g[g["is_solved"] == True]
            sum_rows.append({
                "cohort": cohort,
                "arm": arm,
                "model": MODEL_LABELS.get(arm, arm),
                "n_mols": len(g),
                "n_solved": int(len(solved)),
                "solved_pct": 100.0 * len(solved) / len(g),
                "mean_steps_solved": float(solved["n_steps"].mean()) if len(solved) else np.nan,
                "median_steps_solved": float(solved["n_steps"].median()) if len(solved) else np.nan,
                "pct_solved_le3_steps": 100.0 * float((solved["n_steps"] <= 3).sum()) / len(g),
                "mean_ds": float(g["ds"].mean()),
                "mean_qed": float(g["qed"].mean()),
                "mean_sa": float(g["sa"].mean()),
                "mean_mw": float(g["mw"].mean()),
                "mean_top_score": float(g["top_score"].mean()),
                "mean_pct_precursors_in_stock": float(g["pct_precursors_in_stock"].mean()),
                "mean_brics_bonds": float(g["n_brics_bonds"].mean()),
                "mean_brics_bond_ratio": float(g["brics_bond_ratio"].mean()),
                "mean_brics_frags_in_stock_pct": float(g["brics_frags_in_stock_pct"].mean()),
                "pct_all_brics_in_stock": 100.0 * float(g["brics_all_frags_in_stock"].mean()),
            })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(args.out_dir / "retrosynthesis_summary_by_cohort.csv", index=False)

    # 2. Per-target summary
    pt_rows = []
    for (cohort, arm, target), g in merged.groupby(["cohort", "arm", "target"], sort=False):
        solved = g[g["is_solved"] == True]
        pt_rows.append({
            "cohort": cohort,
            "arm": arm,
            "model": MODEL_LABELS.get(arm, arm),
            "target": target,
            "n_mols": len(g),
            "solved_pct": 100.0 * len(solved) / len(g),
            "mean_steps_solved": float(solved["n_steps"].mean()) if len(solved) else np.nan,
            "mean_ds": float(g["ds"].mean()),
            "mean_sa": float(g["sa"].mean()),
            "mean_brics_frags_in_stock_pct": float(g["brics_frags_in_stock_pct"].mean()),
        })
    pd.DataFrame(pt_rows).to_csv(args.out_dir / "retrosynthesis_per_target.csv", index=False)

    # 3. SA-bin stratified summary (for std_top500)
    sa_bins = [(0.0, 2.5, "SA < 2.5"), (2.5, 3.0, "2.5 <= SA < 3.0"), (3.0, 3.5, "3.0 <= SA < 3.5"), (3.5, 10.0, "SA >= 3.5")]
    bin_rows = []
    std_all = merged[merged["cohort"] == "std_top500"]
    for arm in args.arms:
        ga = std_all[std_all["arm"] == arm]
        for lo, hi, lbl in sa_bins:
            gb = ga[(ga["sa"] >= lo) & (ga["sa"] < hi)]
            if len(gb) == 0:
                continue
            sol = gb[gb["is_solved"] == True]
            bin_rows.append({
                "arm": arm,
                "model": MODEL_LABELS.get(arm, arm),
                "sa_bin": lbl,
                "n_mols": len(gb),
                "solved_pct": 100.0 * len(sol) / len(gb),
                "mean_steps_solved": float(sol["n_steps"].mean()) if len(sol) else np.nan,
                "mean_brics_frags_in_stock_pct": float(gb["brics_frags_in_stock_pct"].mean()),
            })
    pd.DataFrame(bin_rows).to_csv(args.out_dir / "retrosynthesis_sa_stratified.csv", index=False)

    print("\n=== AIZYNTHFINDER RETROSYNTHESIS SUMMARY ===")
    for cohort in ("std_top500", "strict_top500"):
        print(f"\n--- Cohort: {cohort} ---")
        sub = sum_df[sum_df["cohort"] == cohort]
        for _, r in sub.iterrows():
            print(
                f"{r['model']:12s} | n={int(r['n_mols']):3d} | Solved={r['solved_pct']:5.1f}% "
                f"| <=3-step={r['pct_solved_le3_steps']:5.1f}% | Steps={r['mean_steps_solved']:.2f} "
                f"| DS={r['mean_ds']:.2f} | SA={r['mean_sa']:.2f} | BRICS-in-ZINC={r['mean_brics_frags_in_stock_pct']:.1f}% "
                f"| AllBRICS-in-ZINC={r['pct_all_brics_in_stock']:.1f}%"
            )
    print(f"\nAIZYNTH_EVAL_DONE in {time.time() - t_start:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
