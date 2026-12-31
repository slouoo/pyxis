"""Official Augmented Memory, DrugEx, and Saturn baselines on the 5 classic benchmarks.

Must be executed with the official BM1 common310 Python environment:
  ./results/ki18_external_baselines_bm1_preparation_20261106T062418_877785Z/envs/common310/bin/python

Wraps the BM1 `engines.Engine` paired with our
parallel QVina02 scoring daemon (`common_dock.py` in `envs/geam/bin/python`) under the exact
same 5 target receptors, boxes, and 3,000-molecule pool budget.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

BM1_PREP = Path(os.environ.get(
    "PYXIS_BM1_PREP",
    "./results/"
    "ki18_external_baselines_bm1_preparation_20261106T062418_877785Z"
))
GEAM_PYTHON = Path(os.environ.get("PYXIS_GEAM_PYTHON", "python"))
FRAGMENT_MORL = Path(os.environ.get("PYXIS_FRAGMENT_MORL", "."))
BENCHMARK5_TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]


def _completed(summary_path: Path, success_target: int) -> bool:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (summary.get("status") == "completed"
            and summary.get("stats", {}).get("docking_successes") == success_target)


def run_bm1_method_target(
    method: str,
    target: str,
    output_root: Path,
    code_root: Path,
    seed: int = 42,
    success_target: int = 3000,
    batch_size: int | None = None,
    dock_workers: int = 16,
    device: str = "cpu",
) -> Path:
    run_dir = output_root / "runs" / method / target / f"seed{seed}"
    ev_dir = run_dir / "evaluation"
    summary_path = ev_dir / "summary.json"
    scores_path = ev_dir / "scores.jsonl"
    if summary_path.exists() and scores_path.exists() and _completed(summary_path, success_target):
        existing = json.loads(summary_path.read_text())
        if existing["stats"]["docking_successes"] != success_target or existing["status"] != "completed":
            raise ValueError(f"Existing pool has a different budget or is incomplete: {run_dir}")
        print(f"[{method}] Skip already completed: {target}/seed{seed}", flush=True)
        return scores_path

    ev_dir.mkdir(parents=True, exist_ok=True)
    if device == "cpu":
        torch.set_num_threads(4)

    if str(BM1_PREP / "code") not in sys.path:
        sys.path.insert(0, str(BM1_PREP / "code"))
    import engines

    if method == "saturn" and device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Saturn requested CUDA but PyTorch cannot access the GPU")
    engine = engines.Engine(method=method, seed=seed, device=device, backend="official_reference")
    if method == "saturn" and device.startswith("cuda"):
        # BM1's reference Mamba shell implements the checkpoint's original layer API.
        # Its CUDA scan adapter uses the installed mamba_ssm selective_scan kernel.
        sys.path.insert(0, str(BM1_PREP / "backend_compatibility"))
        import fused_scan_adapter
        from models.utils import mamba_cpu_blocks
        fused_scan_adapter.install(mamba_cpu_blocks)
    bs = int(batch_size or engine.config.get("batch_size", 64))

    # The engine retains the caller's GPU visibility. Only docking workers run CPU-only.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(code_root), str(FRAGMENT_MORL)))
    if method == "saturn":
        env["PATH"] = os.pathsep.join([str(GEAM_PYTHON.parent), env["PATH"]])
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
    max_steps = 500

    try:
        while len(accepted_rows) < success_target and step < max_steps:
            step += 1
            request_size = min(bs, success_target - len(accepted_rows)) if method == "saturn" else bs
            raw_smiles, seqs = engine.sample(request_size)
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

            # Attach normalized 3-objective vector (used by DrugEx ParetoTanimotoDistance)
            for rec in records:
                if rec.get("status") == "ok" and rec.get("docking_affinity") is not None:
                    act_norm = min(1.0, max(0.0, -float(rec["docking_affinity"]) / 15.0))
                    rec["objectives"] = [act_norm, float(rec["qed"]), float(rec["sa_desirability"])]
                else:
                    rec["objectives"] = [0.0, 0.0, 0.0]

            for i, rec in enumerate(records):
                canon = rec.get("smiles")
                if rec.get("status") == "ok" and canon and canon not in seen_success:
                    seen_success.add(canon)
                    row = dict(rec)
                    row["input_smiles"] = raw_list[i]
                    row["success_index"] = len(accepted_rows) + 1
                    row["step"] = step
                    accepted_rows.append(row)
                    if len(accepted_rows) >= success_target:
                        break

            engine.update(raw_list, seqs, records)

            if step % 10 == 0 or len(accepted_rows) >= success_target:
                recent = accepted_rows[-64:]
                mean_ds = float(np.mean([r["docking_affinity"] for r in recent])) if recent else 0.0
                print(
                    f"[{method}/{target}] step={step:03d} | unique={len(accepted_rows)}/{success_target} "
                    f"| calls={docking_calls} | recent_DS={mean_ds:.2f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )

        with scores_path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as f:
            for row in accepted_rows[:success_target]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        scores_path.with_suffix(".jsonl.tmp").replace(scores_path)

        summary = {
            "status": "completed" if len(accepted_rows) >= success_target else "max_steps_reached",
            "arm": method,
            "target": target,
            "seed": seed,
            "elapsed_s": round(time.time() - t0, 2),
            "steps": step,
            "batch_size": bs,
            "device": device,
            "stats": {
                "docking_calls": docking_calls,
                "docking_successes": len(accepted_rows[:success_target]),
            },
        }
        if method == "saturn":
            summary.update(engine=engine.info, optimizer_updates=engine.updates,
                           scan_backend="mamba_ssm selective_scan" if device.startswith("cuda") else "reference",
                           gpu=torch.cuda.get_device_name() if device.startswith("cuda") else None)
            if summary["status"] != "completed" or not engine.updates:
                raise RuntimeError(f"Saturn did not complete its pool and learning updates: {summary}")
        summary_path.with_suffix(".json.tmp").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary_path.with_suffix(".json.tmp").replace(summary_path)
        print(f"[{method}/{target}] DONE in {summary['elapsed_s']}s -> {scores_path}", flush=True)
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
    parser = argparse.ArgumentParser(description="Run a BM1 generator on Benchmark5.")
    parser.add_argument("--method", required=True, choices=["augmented_memory", "drugex", "saturn"])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dock-workers", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    for target in args.targets:
        run_bm1_method_target(
            method=args.method,
            target=target,
            output_root=args.output_root,
            code_root=args.code_root,
            seed=args.seed,
            success_target=args.success_target,
            batch_size=args.batch_size,
            dock_workers=args.dock_workers,
            device=args.device,
        )


if __name__ == "__main__":
    main()
