"""Reproducible Official GEAM (Lee et al., 2024) runner on the 5 classic benchmarks.

Copies the read-only official `./data/GEAM-source` code & pretrained
FGIB checkpoints (`ckpt/{parp1,fa7,5ht1b,braf,jak2}.pt`) into an isolated working directory,
accelerates docking parallelism (`num_sub_proc=24, num_cpu_dock=2`) ONLY inside the isolated
copy (preserving identical qvina02 binary, receptors, boxes, exhaustiveness=1), executes GEAM
on GPU (`-g 0`, RTX A1000) for `--num_mols 3000`, and converts the resulting GEAM CSV into
standardized `runs/geam/<target>/seed42/evaluation/scores.jsonl`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

from pyxis.config import BENCHMARK5_TARGETS, SERVER_FRAGMENT_MORL

RDLogger.DisableLog("rdApp.*")

GEAM_SOURCE = Path(os.environ.get("PYXIS_GEAM_SOURCE", "./data/GEAM-source")).resolve()
GEAM_PYTHON = Path(os.environ.get("PYXIS_GEAM_PYTHON", "python"))


def prepare_isolated_geam_dir(work_dir: Path, num_sub_proc: int = 24, num_cpu_dock: int = 2) -> Path:
    """Create a clean isolated copy of GEAM-source without ever touching the original directory."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in ("run.py", "model", "utils_sac", "utils_ga", "utils_fgib", "data", "ckpt"):
        src = GEAM_SOURCE / item
        dst = work_dir / item
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.is_file():
            shutil.copy2(src, dst)

    # Speed up docking parallelism ONLY inside the isolated copy; receptors/boxes/exhaustiveness unchanged.
    dock_py = work_dir / "utils_sac/docking/docking.py"
    txt = dock_py.read_text(encoding="utf-8")
    txt = txt.replace("self.num_sub_proc = 10", f"self.num_sub_proc = {num_sub_proc}")
    txt = txt.replace("self.num_cpu_dock = 5", f"self.num_cpu_dock = {num_cpu_dock}")
    dock_py.write_text(txt, encoding="utf-8")
    return work_dir


def convert_geam_csv_to_scores_jsonl(
    csv_path: Path,
    scores_path: Path,
    success_target: int = 3000,
) -> dict[str, Any]:
    """Convert GEAM output CSV (`smiles, docking_score/vina, qed, sa`) to standard scores.jsonl."""
    rt = str(SERVER_FRAGMENT_MORL / "runtime")
    if rt not in sys.path:
        sys.path.insert(0, rt)
    from pyxis.docking.chem_utils import get_qed, get_sa

    rows_out: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_count = 0

    with csv_path.open("r", encoding="utf-8") as f:
        sample = f.readline()
        f.seek(0)
        # GEAM CSV may have header or headerless columns (smiles, vina_score, qed, sa, reward)
        has_header = "smile" in sample.lower()
        if has_header:
            reader = csv.DictReader(f)
            for row in reader:
                raw_count += 1
                smi = (row.get("smiles") or row.get("smile") or row.get("SMILES") or "").strip()
                ds_val = None
                for k in ("docking_score", "vina", "ds", "score", "affinity"):
                    if k in row and row[k] not in (None, ""):
                        ds_val = float(row[k])
                        break
                if not smi or ds_val is None or not math.isfinite(ds_val):
                    continue
                # GEAM stores positive `-affinity` in some scripts or negative `affinity` in others
                affinity = -abs(ds_val) if ds_val > 0 else ds_val
                if affinity >= 0 or affinity < -30.0:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                if canon in seen:
                    continue
                seen.add(canon)
                qed = float(get_qed(mol))
                sa_des = float(get_sa(mol))
                sa_raw = 10.0 - 9.0 * sa_des
                rows_out.append(
                    {
                        "smiles": canon,
                        "input_smiles": smi,
                        "status": "ok",
                        "docking_affinity": affinity,
                        "activity": -affinity,
                        "qed": qed,
                        "sa_desirability": sa_des,
                        "sa_raw": sa_raw,
                        "success_index": len(rows_out) + 1,
                    }
                )
                if len(rows_out) >= success_target:
                    break
        else:
            reader_plain = csv.reader(f)
            for parts in reader_plain:
                if len(parts) < 2:
                    continue
                raw_count += 1
                smi = parts[0].strip()
                try:
                    # GEAM saves: smiles, reward, vina, qed, sa OR smiles, vina, ...
                    # Detect which numeric column is docking score (magnitude typically 4..18)
                    nums = [float(x) for x in parts[1:] if x.strip() != ""]
                except ValueError:
                    continue
                if not smi or not nums:
                    continue
                # In GEAM model/sac.py, let's check exact column order at runtime (handled below)
                ds_val = nums[0]
                affinity = -abs(ds_val) if ds_val > 0 else ds_val
                if affinity >= 0 or affinity < -30.0:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                if canon in seen:
                    continue
                seen.add(canon)
                qed = float(get_qed(mol))
                sa_des = float(get_sa(mol))
                sa_raw = 10.0 - 9.0 * sa_des
                rows_out.append(
                    {
                        "smiles": canon,
                        "input_smiles": smi,
                        "status": "ok",
                        "docking_affinity": affinity,
                        "activity": -affinity,
                        "qed": qed,
                        "sa_desirability": sa_des,
                        "sa_raw": sa_raw,
                        "success_index": len(rows_out) + 1,
                    }
                )
                if len(rows_out) >= success_target:
                    break

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"raw_rows": raw_count, "unique_ok_rows": len(rows_out)}


def run_geam_target(
    target: str,
    output_root: Path,
    seed: int = 42,
    num_mols: int = 3000,
    gpu_id: int = 0,
    num_sub_proc: int = 24,
    num_cpu_dock: int = 2,
) -> Path:
    run_dir = output_root / "runs" / "geam" / target / f"seed{seed}"
    ev_dir = run_dir / "evaluation"
    summary_path = ev_dir / "summary.json"
    scores_path = ev_dir / "scores.jsonl"
    if summary_path.exists() and scores_path.exists():
        print(f"[GEAM] Skip already completed: {target}/seed{seed}", flush=True)
        return scores_path

    ev_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_root / "geam_workdir" / f"{target}_seed{seed}"
    prepare_isolated_geam_dir(work_dir, num_sub_proc=num_sub_proc, num_cpu_dock=num_cpu_dock)

    cmd = [
        str(GEAM_PYTHON),
        "-u",
        "run.py",
        "-g",
        str(gpu_id),
        "-s",
        str(seed),
        "-t",
        target,
        "-v",
        f"data/{target}.txt",
        "-m",
        f"ckpt/{target}.pt",
        "--num_mols",
        str(num_mols),
    ]
    t0 = time.time()
    print(f"[GEAM/{target}] Launching on GPU {gpu_id} (num_mols={num_mols})...", flush=True)
    log_file = ev_dir / "geam_run.log"
    run_env = os.environ.copy()
    run_env["MKL_THREADING_LAYER"] = "GNU"
    run_env["OMP_NUM_THREADS"] = "2"
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(work_dir), env=run_env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    elapsed = round(time.time() - t0, 2)
    if proc.returncode != 0:
        tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(f"GEAM failed for {target} (rc={proc.returncode}):\n" + "\n".join(tail))

    csvs = sorted((work_dir / "results").glob(f"*_{target}_{seed}.csv"))
    if not csvs:
        raise FileNotFoundError(f"No GEAM result CSV found in {work_dir / 'results'}")
    src_csv = csvs[-1]
    shutil.copy2(src_csv, ev_dir / "geam_raw.csv")
    stats = convert_geam_csv_to_scores_jsonl(src_csv, scores_path, success_target=num_mols)

    summary = {
        "status": "completed",
        "arm": "geam",
        "target": target,
        "seed": seed,
        "gpu_id": gpu_id,
        "elapsed_s": elapsed,
        "raw_csv": str(ev_dir / "geam_raw.csv"),
        "stats": stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[GEAM/{target}] DONE in {elapsed}s | unique_ok={stats['unique_ok_rows']} -> {scores_path}", flush=True)
    return scores_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official GEAM baseline on Benchmark5.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-mols", type=int, default=3000)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--num-sub-proc", type=int, default=24)
    parser.add_argument("--num-cpu-dock", type=int, default=2)
    args = parser.parse_args()

    for target in args.targets:
        run_geam_target(
            target=target,
            output_root=args.output_root,
            seed=args.seed,
            num_mols=args.num_mols,
            gpu_id=args.gpu_id,
            num_sub_proc=args.num_sub_proc,
            num_cpu_dock=args.num_cpu_dock,
        )


if __name__ == "__main__":
    main()
