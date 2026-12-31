"""Launch one SA gating manifest row or smoke run."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SERVER = Path("./data")
BENCH = SERVER / "benchmark5_extra6_20261121"
HOSTS = {"ChemTSv2": "chemtsv2", "GraphGA": "graph_ga", "RationaleRL": "rationalerl"}
ARMS = {"B000": 0., "B050": .5, "B100": 1.}


def select_row(a):
    if a.smoke_host:
        if a.manifest_csv or a.smoke_arm is None or a.smoke_p is None:
            raise ValueError("Smoke mode requires --smoke-arm and --smoke-p without a manifest")
        return dict(generator=a.smoke_host, arm=a.smoke_arm, target=a.smoke_target,
                    seed=a.smoke_seed, search_budget=a.smoke_budget, sa_gate_probability=a.smoke_p,
                    proposal_k=8 if a.smoke_host == "GraphGA" else 12,
                    run_id=f"smoke_{a.smoke_host}_{a.smoke_arm}_{a.smoke_target}_{a.smoke_seed}")
    if a.smoke_arm or a.smoke_p is not None:
        raise ValueError("Smoke options require --smoke-host")
    path = a.manifest_csv or ROOT / "pack/02_B_pilot.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if a.row_index is not None:
        if not 0 <= a.row_index < len(rows):
            raise ValueError("Row index outside manifest")
        return rows[a.row_index]
    matches = [r for r in rows if r["run_id"] == a.run_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {a.run_id}, found {len(matches)}")
    return matches[0]


def host_options(a, host, k):
    zinc = a.geam_source / "data/zinc250k.csv"
    if host == "graph_ga":
        return dict(geam_source=a.geam_source, zinc_csv=zinc, population_size=100,
                    offspring_per_gen=64, oversample_k=k)
    if host == "chemtsv2":
        model = a.plugin_repos_root / "ChemTSv2/model"
        return dict(weights_npz=model / "model_chembl220k.tf25.weights.npz",
                    tokens_pkl=model / "tokens_chembl220k.pkl", proposal_k=k)
    repo = a.plugin_repos_root / "multiobj-rationale"
    return dict(repo=repo, ckpt=repo / "ckpt/chembl-h400beta0.3/model.20", zinc_csv=zinc,
                roots_per_epoch=48, batch_size=32, proposal_k=k, gpu=a.gpu)


def launch(a):
    row = select_row(a)
    host, arm = HOSTS[row["generator"]], row["arm"]
    target, seed = row["target"], int(row["seed"])
    prob = float(row["sa_gate_probability"])
    if ARMS[arm] != prob:
        raise ValueError(f"Probability {prob} does not match {arm}")
    workers = a.dock_workers if a.dock_workers is not None else (8 if host == "rationalerl" else 14)
    options = dict(mode="pyxis_plugin", arm_name=f"{host}_{arm}", target=target, seed=seed,
                   budget=int(row["search_budget"]), sa_gate_probability=prob,
                   budget_mode=a.budget_mode or ("successes" if a.smoke_host else "calls"),
                   sa_stream_id=f"{host}:{target}:inst0", run_id=row["run_id"],
                   dock_workers=workers, runtime=a.runtime, python=a.python, output_root=a.output_root)
    options.update(host_options(a, host, int(row["proposal_k"])))
    cmd = [str(a.python), "-m", f"benchmarks.baselines.run_{host}_plugin"]
    for name, value in options.items():
        cmd.extend(["--" + name.replace("_", "-"), str(value)])
    env = dict(PYTHONPATH=str(a.code_root), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    directory = a.output_root / "runs" / options["arm_name"] / target / f"seed{seed}/evaluation"
    command = shlex.join(cmd)
    if a.dry_run:
        print(json.dumps(dict(command=command, host_key=host, evaluation=directory,
                              env=env, **options), default=str, indent=2))
    if directory.exists():
        summary = directory / "summary.json"
        if not summary.is_file():
            raise ValueError(f"Refusing to overwrite {directory} without summary.json")
        if json.loads(summary.read_text(encoding="utf-8")).get("status") == "completed":
            print("[Skip] Completed", directory)
            return 0
        raise ValueError(f"Refusing to overwrite incomplete run at {directory}")
    if a.dry_run:
        return 0
    print(command, flush=True)
    code = subprocess.run(cmd, env={**os.environ, **env}).returncode
    print(f"Exit code {code}")
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-csv", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--row-index", type=int)
    mode.add_argument("--run-id")
    mode.add_argument("--smoke-host", choices=HOSTS)
    p.add_argument("--smoke-arm", choices=ARMS)
    p.add_argument("--smoke-p", type=float, choices=tuple(ARMS.values()))
    p.add_argument("--smoke-target", default="parp1")
    p.add_argument("--smoke-seed", type=int, default=901)
    p.add_argument("--smoke-budget", type=int, default=240)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--runtime", type=Path, default=BENCH / "data/runtime")
    p.add_argument("--geam-source", type=Path, default=BENCH / "repos/GEAM-source")
    p.add_argument("--plugin-repos-root", type=Path, default=SERVER / "pyxis_plugin_validation_20261207/repos")
    p.add_argument("--dock-workers", type=int)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--budget-mode", choices=("calls", "successes"))
    p.add_argument("--dry-run", action="store_true")
    try:
        return launch(p.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
