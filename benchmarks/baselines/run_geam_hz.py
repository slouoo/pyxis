"""Run GEAM with its native docking oracle in a private Hangzhou workdir."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

from pyxis.config import ALL_BENCHMARK_TARGETS, BENCHMARK5_TARGETS

HZ_PROJECT = Path("./data/benchmark5_extra6_20261121")


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected GEAM source revision at {before!r}")
    return source.replace(before, after)


def _prepare_shared_oracle(source, work, arm, target, static_vocab, patch_sac, fgib_dir=None):
    for name in ("model", "utils_sac", "utils_ga", "utils_fgib"):
        shutil.copytree(source / name, work / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    run = (source / "run.py").read_text()
    run = replace_once(run, "choices=['parp1', 'fa7', '5ht1b', 'braf', 'jak2']",
                       f"choices={ALL_BENCHMARK_TARGETS!r}")
    run = replace_once(run, "env = gym.make('molecule-v0')", "env = gym.make('molecule-v0').unwrapped")
    run = replace_once(run, "sac = SAC(args, vocab, env)\n    sac.run()",
                       "from benchmarks.baselines.geam_native import run_native\n"
                       "    run_native(SAC, args, vocab, env)")
    (work / "run.py").write_text(run)
    # Docking is delegated to common_dock, including reward calculation during training.
    env_path = work / "utils_sac/env.py"
    env_path.write_text(replace_once(env_path.read_text(), "self.predictor = DockingVina(target)",
                                     "self.predictor = None"))
    sac_path = work / "model/sac.py"
    sac = sac_path.read_text()
    if patch_sac is not None:
        sac = patch_sac(sac)
        # The shared-oracle adapter reads the queue length to label each scored row.
        sac = replace_once(sac, "        self.max_vocab_update = 0\n",
                           "        self.max_vocab_update = 0\n        self.ga_smiles_list = []\n")
    sac = replace_once(sac, "num_generated += n_reward\n                    pbar.update(n_reward)",
                       "accepted = self.env.benchmark_count()\n                    pbar.update(accepted - num_generated)"
                       "\n                    num_generated = accepted")
    (work / "data").mkdir()
    if arm == "geam":
        fgib_root = Path(fgib_dir) if fgib_dir is not None else source
        vocab = fgib_root / "data" / f"{target}.txt"
        shutil.copy2(vocab, work / "data/vocab.csv")
        (work / "ckpt").mkdir()
        shutil.copy2(fgib_root / "ckpt" / f"{target}.pt", work / "ckpt" / f"{target}.pt")
    else:
        vocab = static_vocab
        motifs = vocab.read_text().splitlines()
        if not motifs or any(not s.strip() or "," in s for s in motifs):
            raise ValueError(f"Expected one static FREED motif per line in {vocab}")
        (work / "data/vocab.csv").write_text("".join(f"{s.strip()},1\n" for s in motifs))
    sac_path.write_text(sac)
    return vocab


def _training_options(args):
    options = []
    for name in ("start_steps", "update_after", "update_every", "batch_size"):
        value = getattr(args, name)
        if value is not None:
            options.extend([f"--{name}", str(value)])
    return options


def _run_shared_oracle(args, arm, implementation, patch_sac, extra_options):
    """Keep the existing multi-target, instrumented slurm_sac_smoke.sh entry point."""
    project = args.project_root.resolve()
    root = (args.output_root or project).resolve()
    work_parent = root / "work" / arm
    work_parent.mkdir(parents=True, exist_ok=True)
    for target in args.targets:
        work = Path(tempfile.mkdtemp(prefix=f"{target}-s{args.seed}-", dir=work_parent))
        vocab = _prepare_shared_oracle(project / "repos/GEAM-source", work, arm, target,
                                       args.static_vocab or project / "data/motifs_91.txt", patch_sac,
                                       fgib_dir=args.fgib_dir)
        cfg = dict(arm=arm, output=str(root), runtime=str(project / "data/runtime"), workers=args.workers,
                   require_update=args.require_update, vocab_size=len(vocab.read_text().splitlines()),
                   vocab_source=str(vocab), vocab_sha256=hashlib.sha256(vocab.read_bytes()).hexdigest(),
                   implementation=implementation)
        cfg_path = work / "benchmark_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        env = os.environ.copy()
        env.update(BENCHMARK5_SAC_CONFIG=str(cfg_path), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONHASHSEED=str(args.seed), DGLBACKEND="pytorch", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        cmd = [sys.executable, "-u", "run.py", "-g", str(args.gpu_id), "-s", str(args.seed), "-t", target,
               "-v", "data/vocab.csv", "-m", f"ckpt/{target}.pt", "--num_mols", str(args.num_mols),
               *extra_options, *_training_options(args)]
        subprocess.run(cmd, cwd=work, env=env, check=True)


def _prepare_native_workdir(source: Path, work: Path, num_sub_proc: int, num_cpu_dock: int):
    if not (source / "run.py").is_file():
        raise FileNotFoundError(source / "run.py")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(source, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "results", "tmp"))

    dock = work / "utils_sac" / "docking" / "docking.py"
    code = dock.read_text(encoding="utf-8")
    code = replace_once(code, "self.num_sub_proc = 10\n", f"self.num_sub_proc = {num_sub_proc}\n")
    code = replace_once(code, "self.num_cpu_dock = 5\n", f"self.num_cpu_dock = {num_cpu_dock}\n")
    dock.write_text(code, encoding="utf-8")

    # Gym wrappers can shadow smile_list on assignment, separating logged SMILES from rewards.
    entry = work / "run.py"
    code = entry.read_text(encoding="utf-8")
    wrapped = "env = gym.make('molecule-v0')\n"
    if wrapped in code:
        entry.write_text(replace_once(code, wrapped, "env = gym.make('molecule-v0').unwrapped\n"), encoding="utf-8")


def _convert_scores(csv_path: Path, scores_path: Path, runtime: Path, budget: int) -> dict:
    # Load this project's file even if another package called utils is installed.
    spec = importlib.util.spec_from_file_location("hz_chem_utils", runtime / "utils" / "chem_utils.py")
    chem_utils = importlib.util.module_from_spec(spec)
    # chem_utils imports its bundled sascorer as a top-level module.
    sys.path[:0] = [str(runtime), str(runtime / "utils")]
    try:
        spec.loader.exec_module(chem_utils)
    finally:
        del sys.path[:2]
    from rdkit import Chem

    raw_rows = 0
    seen = set()
    with csv_path.open(encoding="utf-8", newline="") as raw, scores_path.open("w", encoding="utf-8") as scores:
        for row in csv.reader(raw):
            raw_rows += 1
            if len(row) != 5 or len(seen) >= budget:
                continue
            # SAC writes smiles, rv, rq, rs, ext_rew. rv is the negated Vina affinity.
            smiles = row[0].strip()
            try:
                affinity = -float(row[1])
            except ValueError:
                continue
            if not smiles or not -30.0 <= affinity < 0.0:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if canonical in seen:
                continue
            qed = float(chem_utils.get_qed(mol))
            sa_desirability = float(chem_utils.get_sa(mol))
            if not (math.isfinite(qed) and math.isfinite(sa_desirability)):
                continue
            seen.add(canonical)
            record = {
                "smiles": canonical,
                "input_smiles": smiles,
                "status": "ok",
                "docking_affinity": affinity,
                "activity": -affinity,
                "qed": qed,
                "sa_desirability": sa_desirability,
                "sa_raw": 10.0 - 9.0 * sa_desirability,
                "success_index": len(seen),
            }
            scores.write(json.dumps(record, allow_nan=False) + "\n")
    return {"raw_rows": raw_rows, "unique_ok_rows": len(seen)}


def _run_hz(args, arm, implementation, patch_sac, extra_options):
    import fcntl  # Hangzhou Slurm nodes run Linux.

    root = args.hz_root.resolve()
    target, seed = args.target, args.seed
    work = root / "workdirs" / f"{arm}_{target}_seed{seed}"
    evaluation = root / "runs" / arm / target / f"seed{seed}" / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    python_bin = args.python_bin.expanduser().absolute()  # Keep the selected environment's bin even for a symlink.
    num_sub_proc = args.num_sub_proc
    if num_sub_proc is None:
        cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        num_sub_proc = max(1, int(cpus) // args.num_cpu_dock) if cpus else 24

    # A duplicate submission must not replace another job's live source or CSV.
    with (evaluation / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_native_workdir(root / "repos" / "GEAM-source", work, num_sub_proc, args.num_cpu_dock)
        if patch_sac is not None:
            sac = work / "model" / "sac.py"
            sac.write_text(patch_sac(sac.read_text(encoding="utf-8")), encoding="utf-8")

        cmd = [str(python_bin), "-u", "run.py", "-g", str(args.gpu_id), "-s", str(seed), "-t", target,
               "-v", f"data/{target}.txt", "-m", f"ckpt/{target}.pt", "--num_mols", str(args.num_mols),
               *extra_options, *_training_options(args)]
        env = os.environ.copy()
        env["PATH"] = str(python_bin.parent) + os.pathsep + env.get("PATH", "")
        env["MKL_THREADING_LAYER"] = "GNU"
        started = time.monotonic()
        print(f"[{arm}/{target}/seed{seed}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)

        csvs = list((work / "results").glob(f"*_{target}_{seed}.csv"))
        if len(csvs) != 1:
            raise RuntimeError(f"Expected one new CSV for {target}/seed{seed} in {work / 'results'}, found {csvs}")
        with tempfile.TemporaryDirectory(dir=evaluation) as staging:
            stage = Path(staging)
            stats = _convert_scores(csvs[0], stage / "scores.jsonl", root / "data" / "runtime", args.num_mols)
            raw_name = f"{arm}_raw.csv"
            shutil.copy2(csvs[0], stage / raw_name)
            summary = dict(status="completed", arm=arm, implementation=implementation, target=target, seed=seed,
                           gpu_id=args.gpu_id, num_mols=args.num_mols, num_sub_proc=num_sub_proc,
                           num_cpu_dock=args.num_cpu_dock, elapsed_s=round(time.monotonic() - started, 2),
                           command=cmd, raw_csv=str(evaluation / raw_name), stats=stats)
            (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            # Publish the summary last so an interrupted replacement cannot certify mixed results.
            summary_path = evaluation / "summary.json"
            if summary_path.exists():
                summary_path.unlink()
            for name in (raw_name, "scores.jsonl", "summary.json"):
                (stage / name).replace(evaluation / name)
        print(f"[{arm}/{target}/seed{seed}] {stats['unique_ok_rows']} unique scores in {evaluation}", flush=True)


def _positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive count")
    return count


def run_cli(arm: str, implementation: str, patch_sac: Callable[[str], str] | None = None, extra_options=()):
    # The earlier multi-target CLI drives slurm_sac_smoke.sh with a separate shared oracle.
    # Parse each interface separately so a flag can never silently select a different oracle.
    flags = {arg.partition("=")[0] for arg in sys.argv[1:]}
    native_flags = {"--hz-root", "--target", "--python-bin", "--num-sub-proc", "--num-cpu-dock"}
    native = bool(flags & native_flags) or flags in ({"-h"}, {"--help"})
    parser = argparse.ArgumentParser(description=f"Run {arm.upper()} on a Hangzhou A40.", allow_abbrev=False)
    if native:
        parser.add_argument("--hz-root", type=Path, default=HZ_PROJECT, help="Project containing repos/GEAM-source and data/runtime")
        parser.add_argument("--target", choices=BENCHMARK5_TARGETS, required=True)
        parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
        parser.add_argument("--num-sub-proc", type=_positive_count, help="Docking processes (default fits the Slurm CPU allocation)")
        parser.add_argument("--num-cpu-dock", type=_positive_count, default=2)
    else:
        parser.add_argument("--project-root", type=Path, default=HZ_PROJECT)
        parser.add_argument("--targets", nargs="+", choices=ALL_BENCHMARK_TARGETS, default=BENCHMARK5_TARGETS)
        parser.add_argument("--fgib-dir", type=Path, default=None,
                            help="Directory containing data/{target}.txt and ckpt/{target}.pt for Extra10 targets")
        parser.add_argument("--output-root", type=Path)
        parser.add_argument("--workers", type=_positive_count, default=16)
        parser.add_argument("--static-vocab", type=Path)
        parser.add_argument("--require-update", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-mols", "--success-target", type=_positive_count, default=3000)
    parser.add_argument("--gpu-id", "-g", type=int, default=0)
    parser.add_argument("--start-steps", "--start_steps", type=int)
    parser.add_argument("--update-after", "--update_after", type=int)
    parser.add_argument("--update-every", "--update_every", type=int)
    parser.add_argument("--batch-size", type=_positive_count)
    args = parser.parse_args()
    if args.update_every is not None and args.update_every < 2:
        parser.error("--update-every must be at least 2 (docking runs every half interval)")
    runner = _run_hz if native else _run_shared_oracle
    runner(args, arm, implementation, patch_sac, extra_options)


def main():
    run_cli("geam", "Official GEAM SAC, FGIB and Graph GA")


if __name__ == "__main__":
    main()
