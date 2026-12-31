"""Reproducible Official REINVENT4 baseline on the 5 classic GEAM/MOOD benchmarks.

Must be executed with the official REINVENT4 Python environment:
  ./results/ki18_external_baselines_bm1_preparation_20261106T062418_877785Z/envs/reinvent4/bin/python

Uses:
- Official `reinvent_pubchem.prior` + `reinvent.models.reinvent.models.model.Model`
- Official DAP RL loss (`sigma=128`, `lr=1e-4`, `batch_size=64`)
- Official `IdenticalMurckoScaffold(bucket_size=10)` diversity filter
- Exact same QVina02 docking oracle (`common_dock.py` daemon in `envs/geam/bin/python`)
  and GEAM/MOOD multi-objective reward `clip(-DS, 0, 20)/20 * QED * SA_norm`
- 3,000 unique valid docked molecules per target.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

BM1_PREP = Path(
    "./results/"
    "ki18_external_baselines_bm1_preparation_20261106T062418_877785Z"
)
GEAM_PYTHON = Path(os.environ.get("PYXIS_GEAM_PYTHON", "python"))
BENCHMARK5_TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]


def _load_diversity_filter():
    root = BM1_PREP / "sources/saturn_api"
    for name in ("diversity_filter",):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(root / name)]
            sys.modules[name] = m
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from diversity_filter.dataclass import DiversityFilterParameters
    from diversity_filter.diversity_filter import DiversityFilter

    return DiversityFilter(DiversityFilterParameters(name="IdenticalMurckoScaffold", bucket_size=10))


def _load_dap():
    p = BM1_PREP / "source_metadata/reinvent4_reward.py"
    spec = importlib.util.spec_from_file_location("b5_r4_dap", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.dap_strategy


def run_reinvent_target(
    target: str,
    output_root: Path,
    code_root: Path,
    seed: int = 42,
    success_target: int = 3000,
    batch_size: int = 64,
    sigma: float = 128.0,
    lr: float = 1e-4,
    dock_workers: int = 32,
) -> Path:
    run_dir = output_root / "runs" / "reinvent" / target / f"seed{seed}"
    ev_dir = run_dir / "evaluation"
    summary_path = ev_dir / "summary.json"
    scores_path = ev_dir / "scores.jsonl"
    if summary_path.exists() and scores_path.exists():
        print(f"[REINVENT4] Skip already completed: {target}/seed{seed}", flush=True)
        return scores_path

    ev_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    # Register official reinvent4_api namespace packages (mirrors BM1 engines.py)
    r4_root = BM1_PREP / "sources/reinvent4_api"
    for name in ("reinvent", "reinvent.models", "reinvent.models.reinvent", "reinvent.models.reinvent.models"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(r4_root / Path(*name.split(".")))]
            sys.modules[name] = mod
    from reinvent.models.reinvent.models.model import Model

    prior_path = BM1_PREP / "assets/reinvent4/reinvent_pubchem.prior"
    saved = torch.load(prior_path, map_location="cpu", weights_only=False)
    device = torch.device("cpu")
    agent = Model.create_from_dict(saved, mode="training", device=device)
    prior = Model.create_from_dict(saved, mode="training", device=device)
    prior.network.eval()
    for p in prior.network.parameters():
        p.requires_grad_(False)
    agent.network.train()

    optimizer = torch.optim.Adam(agent.network.parameters(), lr=lr)
    dap_strategy = _load_dap()
    diversity = _load_diversity_filter()

    # Launch persistent QVina02 scoring daemon inside `geam` conda env
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{code_root}:."
    env["CUDA_VISIBLE_DEVICES"] = ""
    daemon = subprocess.Popen(
        [
            str(GEAM_PYTHON),
            "-u",
            "-m",
            "benchmarks.baselines.common_dock",
            "--target",
            target,
            "--workers",
            str(dock_workers),
            "--docking-cpu",
            "1",
            "--docking-seed",
            str(seed),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        env=env,
        bufsize=1,
    )

    t0 = time.time()
    seen_success: set[str] = set()
    accepted_rows: list[dict[str, Any]] = []
    step = 0
    docking_calls = 0
    max_steps = 400

    try:
        while len(accepted_rows) < success_target and step < max_steps:
            step += 1
            with torch.no_grad():
                _, raw_smiles, _ = agent.sample(batch_size)
            raw_list = list(raw_smiles)

            assert daemon.stdin is not None and daemon.stdout is not None
            daemon.stdin.write(json.dumps({"op": "score", "smiles": raw_list}) + "\n")
            daemon.stdin.flush()
            resp_line = daemon.stdout.readline()
            if not resp_line:
                raise RuntimeError("QVina02 scoring daemon terminated unexpectedly")
            resp = json.loads(resp_line)
            if "error" in resp:
                raise RuntimeError(resp["error"])
            records = resp["records"]
            docking_calls = int(resp.get("docking_calls", docking_calls))

            # Collect unique valid molecules in this batch for DAP update + pool logging
            upd_idx: list[int] = []
            batch_seen: set[str] = set()
            for i, rec in enumerate(records):
                canon = rec.get("smiles")
                if canon and canon not in batch_seen:
                    batch_seen.add(canon)
                    upd_idx.append(i)
                if rec.get("status") == "ok" and canon and canon not in seen_success:
                    seen_success.add(canon)
                    row = dict(rec)
                    row["success_index"] = len(accepted_rows) + 1
                    row["step"] = step
                    accepted_rows.append(row)
                    if len(accepted_rows) >= success_target:
                        break

            if upd_idx:
                smis_arr = np.array([raw_list[i] for i in upd_idx])
                rew_arr = np.array(
                    [
                        max(0.0, float(records[i].get("search_reward") or 0.0))
                        if records[i].get("status") == "ok"
                        else 0.0
                        for i in upd_idx
                    ],
                    dtype=np.float32,
                )
                diversity.update(smis_arr)
                pen_rew = diversity.penalize_reward(smis_arr, rew_arr)

                with torch.no_grad():
                    prior_ll = -prior.likelihood_smiles(smis_arr)
                agent_ll = -agent.likelihood_smiles(smis_arr)
                loss, _ = dap_strategy(
                    agent_ll,
                    torch.tensor(pen_rew, dtype=torch.float32, device=device),
                    prior_ll,
                    sigma,
                )
                mean_loss = loss.mean()
                if torch.isfinite(mean_loss):
                    optimizer.zero_grad()
                    mean_loss.backward()
                    optimizer.step()

            if step % 10 == 0 or len(accepted_rows) >= success_target:
                recent = accepted_rows[-64:]
                mean_ds = float(np.mean([r["docking_affinity"] for r in recent])) if recent else 0.0
                print(
                    f"[REINVENT4/{target}] step={step:03d} | unique={len(accepted_rows)}/{success_target} "
                    f"| calls={docking_calls} | recent_DS={mean_ds:.2f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )

        with scores_path.open("w", encoding="utf-8") as f:
            for row in accepted_rows[:success_target]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "status": "completed" if len(accepted_rows) >= success_target else "max_steps_reached",
            "arm": "reinvent",
            "target": target,
            "seed": seed,
            "elapsed_s": round(time.time() - t0, 2),
            "steps": step,
            "batch_size": batch_size,
            "sigma": sigma,
            "lr": lr,
            "stats": {
                "docking_calls": docking_calls,
                "docking_successes": len(accepted_rows[:success_target]),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[REINVENT4/{target}] DONE in {summary['elapsed_s']}s -> {scores_path}", flush=True)
    finally:
        if daemon.poll() is None and daemon.stdin is not None:
            try:
                daemon.stdin.write('{"op":"close"}\n')
                daemon.stdin.flush()
                daemon.stdout.readline()
            except Exception:
                pass
            daemon.stdin.close()
        daemon.wait(timeout=30)

    return scores_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official REINVENT4 baseline on Benchmark5.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dock-workers", type=int, default=32)
    args = parser.parse_args()

    for target in args.targets:
        run_reinvent_target(
            target=target,
            output_root=args.output_root,
            code_root=args.code_root,
            seed=args.seed,
            success_target=args.success_target,
            batch_size=args.batch_size,
            sigma=args.sigma,
            lr=args.lr,
            dock_workers=args.dock_workers,
        )


if __name__ == "__main__":
    main()
