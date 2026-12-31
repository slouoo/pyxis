"""Evaluate the official Graph-GRPO lead-optimization checkpoints with Benchmark5 QVina02."""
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


TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
FRAGMENT_MORL = Path(".")
ROOT = FRAGMENT_MORL / "output/benchmark5"
GEAM_PYTHON = Path(os.environ.get("PYXIS_GEAM_PYTHON", "python"))


def load_flow_checkpoint(model, checkpoint_path, device):
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    weights = checkpoint.get("state_dict", checkpoint)
    # The five Lightning checkpoints wrap the flow model under one extra "model.".
    # Upstream's strict=False load into the inner model otherwise skips its parameters.
    if any(key.startswith("model.model.") for key in weights):
        weights = {key.removeprefix("model."): value for key, value in weights.items()
                   if key.startswith("model.")}

    expected = model.state_dict()
    compatible = {key: value for key, value in weights.items()
                  if key in expected and value.shape == expected[key].shape}
    missing = sorted(set(dict(model.named_parameters())) - compatible.keys())
    if missing:
        raise ValueError(f"{checkpoint_path} lacks compatible weights for {missing[:5]}")
    model.load_state_dict(compatible, strict=False)
    if "node_count_prob" in weights and "node_count_prob" not in compatible:
        model.update_node_count_dist(weights["node_count_prob"])
    model.on_load_checkpoint(checkpoint)


def build_proposer(repo_root, checkpoint, target, batch_size, device):
    from hydra import compose, initialize_config_dir

    # Upstream imports SwanLab even for inference, where there is no active training run.
    if "swanlab" not in sys.modules and importlib.util.find_spec("swanlab") is None:
        offline_logger = types.ModuleType("swanlab")
        offline_logger.run = None
        sys.modules["swanlab"] = offline_logger

    from grpo.eval_sampler import GraphGRPOProposer

    class LeadOptProposer(GraphGRPOProposer):
        def _load_checkpoint_if_available(self):
            # The trainer constructs its reference model immediately after this hook.
            load_flow_checkpoint(self.model, self.cfg.grpo.resume_from_checkpoint, self.device)

    with initialize_config_dir(version_base="1.3", config_dir=str(repo_root / "configs")):
        cfg = compose(config_name="config", overrides=[
            "+experiment=zinc", f"+grpo=lead_opt_{target}",
            # This upstream mode initializes the ZINC dimensions and priors without training data.
            "dataset.empty=true", "train.num_workers=0",
            # propose() reads these sizes internally, including variations per refinement base.
            f"++grpo.round0_samples={batch_size}", f"++grpo.eval_batch_size={batch_size}",
            f"++grpo.refine_num_vars_early={batch_size}", f"++grpo.refine_num_vars_late={batch_size}",
        ])
    cfg.dataset.datadir = str(repo_root / cfg.dataset.datadir)
    cfg.grpo.resume_from_checkpoint = str(checkpoint)
    return LeadOptProposer(cfg=cfg, device=device)


def start_docking(code_root, target, workers, seed):
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join((str(code_root), str(FRAGMENT_MORL))),
        PATH=os.pathsep.join((str(GEAM_PYTHON.parent), env["PATH"])),
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    return subprocess.Popen(
        [str(GEAM_PYTHON), "-u", "-m", "benchmarks.baselines.common_dock",
         "--target", target, "--workers", str(workers), "--docking-cpu", "1",
         "--docking-seed", str(seed)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
        cwd=code_root, env=env, text=True, bufsize=1,
    )


def dock_request(daemon, request):
    daemon.stdin.write(json.dumps(request) + "\n")
    daemon.stdin.flush()
    line = daemon.stdout.readline()
    if not line:
        raise RuntimeError(f"QVina02 exited before replying to {request['op']} (exit {daemon.poll()})")
    response = json.loads(line)
    if "error" in response:
        raise RuntimeError(f"QVina02 failed: {response['error']}")
    return response


def collect_pool(proposer, daemon, target, seed, batch_size, success_target):
    replay = {}
    state = {"seed": seed, "round_idx": 0, "propose_idx": 0, "n_oracle": 0}
    accepted = {}
    while len(accepted) < success_target:
        proposed = proposer.propose(batch_size=batch_size, replay=replay, state=state)
        step = state["round_idx"]  # propose() advances round_idx and propose_idx.
        rewards = []
        while len(rewards) < len(proposed) and len(accepted) < success_target:
            size = min(batch_size, success_target - len(accepted))
            batch = proposed[len(rewards):len(rewards) + size]
            response = dock_request(daemon, {"op": "score", "smiles": batch})
            records = response["records"]
            if len(records) != len(batch):
                raise RuntimeError(f"QVina02 returned {len(records)} records for {len(batch)} proposals")
            state["n_oracle"] = int(response["docking_calls"])
            for original, record in zip(batch, records):
                rewards.append(float(record["search_reward"]))
                canonical = record["smiles"]
                if record["status"] == "ok" and canonical and canonical not in accepted:
                    accepted[canonical] = dict(record, input_smiles=original,
                                               success_index=len(accepted) + 1, step=step)
        if rewards:
            # Only the original strings index the upstream proposer's pending graph table.
            proposer.observe(proposed[:len(rewards)], rewards, replay=replay, state=state)
        if step % 10 == 0 or len(accepted) == success_target:
            print(f"[Graph-GRPO/{target}] round={step} unique={len(accepted)}/{success_target} "
                  f"docking_calls={state['n_oracle']}", flush=True)
    return accepted.values(), state["round_idx"], state["n_oracle"]


def completed(evaluation, settings):
    try:
        summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "completed" or any(summary.get(k) != v for k, v in settings.items()):
            return False
        with (evaluation / "scores.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        unique = {row["smiles"] for row in rows if row["status"] == "ok" and row["smiles"]}
        return len(unique) == len(rows) == summary["stats"]["docking_successes"] == settings["success_target"]
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def run_target(args, target):
    import fcntl
    import numpy as np
    import torch

    evaluation = args.output_root / "runs" / "graph_grpo" / target / f"seed{args.seed}" / "evaluation"
    checkpoint = args.ckpt_dir / f"lead_opt_{target}.ckpt"
    settings = {
        "arm": "graph_grpo", "target": target, "seed": args.seed, "success_target": args.success_target,
        "batch_size": args.batch_size, "dock_workers": args.dock_workers, "device": args.device,
        "checkpoint": str(checkpoint),
    }
    evaluation.mkdir(parents=True, exist_ok=True)
    with (evaluation.parent / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if completed(evaluation, settings):
            print(f"[Graph-GRPO/{target}] completed pool already exists at {evaluation}", flush=True)
            return
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        started = time.monotonic()
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        print(f"[Graph-GRPO/{target}] loading {checkpoint} on {device}", flush=True)
        proposer = build_proposer(args.repo_root, checkpoint, target, args.batch_size, device)
        with start_docking(args.code_root, target, args.dock_workers, args.seed) as daemon:
            rows, steps, calls = collect_pool(
                proposer, daemon, target, args.seed, args.batch_size, args.success_target,
            )
            if not dock_request(daemon, {"op": "close"}).get("ok"):
                raise RuntimeError("QVina02 failed to acknowledge shutdown")
        if daemon.returncode:
            raise RuntimeError(f"QVina02 exited with status {daemon.returncode}")

        summary = dict(settings, status="completed", steps=steps, elapsed_s=round(time.monotonic() - started, 2),
                       stats={"docking_calls": calls, "docking_successes": len(rows)})
        scores_path = evaluation / "scores.jsonl"
        summary_path = evaluation / "summary.json"
        scores_tmp = scores_path.with_suffix(".jsonl.tmp")
        summary_tmp = summary_path.with_suffix(".json.tmp")
        with scores_tmp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        summary_tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        # Publish the completion marker after its matching scores, including on a retry.
        summary_path.unlink(missing_ok=True)
        scores_tmp.replace(scores_path)
        summary_tmp.replace(summary_path)
        print(f"[Graph-GRPO/{target}] saved {len(rows)} unique molecules to {scores_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=ROOT / "extra6_repos/Graph-GRPO")
    parser.add_argument("--ckpt-dir", type=Path, help="Defaults to REPO_ROOT/checkpoint")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Graphs per sampling/refinement call and maximum SMILES per docking request")
    parser.add_argument("--dock-workers", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.batch_size, args.dock_workers, args.success_target) < 1:
        parser.error("--batch-size, --dock-workers and --success-target must be positive")
    args.repo_root = args.repo_root.expanduser().resolve()
    args.code_root = args.code_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.ckpt_dir = (args.ckpt_dir or args.repo_root / "checkpoint").expanduser().resolve()
    sys.path[:0] = [str(args.repo_root / "src"), str(args.repo_root)]
    for target in args.targets:
        run_target(args, target)


if __name__ == "__main__":
    main()
