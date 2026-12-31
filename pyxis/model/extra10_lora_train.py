"""Train one Extra10 adapter with the frozen native policy and isolated chemistry subprocesses."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory, mkdtemp
import time

from pyxis import config


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _checkpoint(root, policy, optimizer, guide, scorer, cuda):
    """Commit model, random streams and log offsets together after a complete group."""
    import numpy as np
    import torch

    rng_name, rng_keys, *rng_tail = np.random.get_state()
    state = {
        "adapter": {k: p.detach().cpu() for k, p in policy.model.named_parameters() if p.requires_grad},
        "version": policy.version, "optimizer": optimizer.state_dict(), "guide": guide.state_dict(),
        "python_rng": random.getstate(), "numpy_rng": (rng_name, rng_keys.tolist(), *rng_tail),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None,
        "stats": dict(scorer.stats), "keys": list(scorer.cache),
        "offsets": {p.name: p.stat().st_size for p in root.glob("*.jsonl")},
    }
    tmp = root / "resume.tmp"
    torch.save(state, tmp)
    tmp.replace(root / "resume.pt")


def _restore(root, policy, optimizer, guide, scorer):
    import numpy as np
    import torch

    state = torch.load(root / "resume.pt", map_location="cpu", weights_only=True)
    guide.load_state_dict(state["guide"])
    policy.model.load_state_dict(state["adapter"], strict=False)
    policy.version = state["version"]
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    name, keys, *tail = state["numpy_rng"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    for name in ("scores.jsonl", "trajectories.jsonl", "metrics.jsonl"):
        path = root / name
        offset = state["offsets"][name]
        if path.stat().st_size < offset:
            raise ValueError(f"Truncated training log {path}")
        with path.open("r+b") as f:
            f.truncate(offset)
    with (root / "scores.jsonl").open(encoding="utf-8") as f:
        scorer.cache.update(zip(state["keys"], map(json.loads, f), strict=True))
    scorer.stats.update(state["stats"])


def train(args):
    root = args.output_dir.resolve()
    if (root / "COMPLETED.json").exists():
        print(f"Already completed {root}")
        return
    if min(args.groups, args.group_size, args.docking_workers) < 1 or args.hv_switch < 0:
        raise ValueError("Positive group counts, sizes and workers and nonnegative hv-switch required")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()) and not args.resume:
        raise FileExistsError(f"Use --resume or an empty output directory for {root}")
    if args.resume and not (root / "resume.pt").is_file():
        raise FileNotFoundError(root / "resume.pt")
    if int(args.exhaustiveness) < 1 or int(args.docking_cpu) < 1:
        raise ValueError("Docking CPU count and exhaustiveness must be positive")
    cfg = {
        "target": args.target, "target_geometry": config.get_extra10_target_geometry(args.target, args.receptor_dir),
        "activity_bounds": [0, 15], "weights": list(args.weights), "qed_min": 0.0, "sa_raw_max": 10.0,
        "docking_cpu": int(args.docking_cpu), "docking_seed": 42,
        "docking_exhaustiveness": int(args.exhaustiveness),
        "timeout_gen3d": 30, "timeout_conversion": 30, "timeout_dock": args.timeout_dock,
        "activity_utility": {
            "qed_threshold": args.qed_threshold, "sa_threshold": args.sa_threshold, "activity_scale": 15.0,
            "infeasible_offset": 0.05, "violation_weight": 0.5, "failed_reward": -2.0,
        },
    }
    receptor = Path(cfg["target_geometry"]["receptor_file"])
    if not receptor.is_file():
        raise FileNotFoundError(receptor)

    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

    import numpy as np
    import torch
    from pyxis.model.morl.common import append_json, sha256
    from pyxis.model.morl.hypervolume import HypervolumeGuide
    from pyxis.model.morl.optimization import update_group
    from pyxis.model.morl.pareto import advantages
    from pyxis.docking import sascorer as sa

    from pyxis.model import native_policy as native
    from pyxis.search.runtime import scoring
    if getattr(scoring.EvidenceDocking, "_pyxis_fast_chem_patched", False):
        raise RuntimeError("Start training in a fresh process without the search fork hook")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    policy = native.NativePolicy(
        base_checkpoint=str(config.SERVER_NATIVE_BASE), base_sha256=config.SERVER_NATIVE_BASE_SHA,
        vocab_path=str(config.SERVER_VOCAB), vocab_sha256=config.SERVER_VOCAB_SHA,
        source_model_path=str(config.SERVER_NATIVE_MODEL_SRC), device=args.device, rank=8, alpha=16,
    )
    policy.model.float().eval()
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=2e-4, weight_decay=0.01)
    contract = dict(target=args.target, seed=args.seed, groups=args.groups, group_size=args.group_size,
                    hv_switch=args.hv_switch, scoring=cfg, receptor_sha256=sha256(receptor), device=args.device)
    guide = HypervolumeGuide(args.weights, reference=[0, 0, 0], ema_decay=0.9, gain_scale=0.001, contract=contract)
    if sa._fscores is None:
        sa.readFragmentScores()

    scorer_type = scoring.BatchScorer
    if args.resume:
        # A killed group can leave immutable attempt directories. Replay into fresh evidence paths.
        attempts = Path(mkdtemp(prefix="resumed_artifacts_", dir=root))

        class ResumedScorer(scoring.BatchScorer):
            def _one(self, smi):
                core = scoring.CoreScorer(self.config, artifact_dir=attempts)
                try:
                    return core.score(smi)
                finally:
                    core.close()

        scorer_type = ResumedScorer

    scorer = scorer_type(cfg, root, max_docking_calls=args.groups * args.group_size, workers=args.docking_workers)
    start = time.monotonic()
    try:
        if args.resume:
            _restore(root, policy, optimizer, guide, scorer)
        else:
            for name in ("scores", "metrics", "trajectories"):
                (root / f"{name}.jsonl").touch(exist_ok=False)
            _checkpoint(root, policy, optimizer, guide, scorer, cuda)

        for i in range(guide.revision, args.groups):
            trajectories = [policy.sample(max_tokens=256, max_fragments=10, prefix=None)
                            for _ in range(args.group_size)]
            records = scorer.score_batch([t.smiles if t.termination == "eos" else None for t in trajectories])
            mode = "hypervolume" if i < args.hv_switch else "pareto"
            batch = guide.prepare(records)
            adv = batch.advantages if mode == "hypervolume" else advantages(records, args.weights, mode)
            for j, (t, rec, a) in enumerate(zip(trajectories, records, adv, strict=True)):
                append_json(root / "trajectories.jsonl", dict(
                    group_index=i, candidate_index=j, stage=mode, trajectory=t.to_dict(),
                    record=rec, advantage=float(a), hv_gain=batch.diagnostics["individual_gains"][j],
                ))
            apply = max(abs(float(a)) for a in adv) >= 1e-8
            metrics = (update_group(policy, optimizer, trajectories, adv, clip_epsilon=0.2, kl_beta=0.02)
                       if apply else {"skipped": "zero group advantage"})
            guide.commit(batch)
            append_json(root / "metrics.jsonl", dict(
                target=args.target, seed=args.seed, group=i + 1, stage=mode, actual_updates=policy.version,
                optimizer_update_applied=apply, oracle=scorer.stats, metrics=metrics, hv=batch.diagnostics,
                elapsed_seconds=time.monotonic() - start,
            ))
            if i + 1 in (128, 256, 384, 512, args.groups):
                adapter = root / f"adapter_group_{i:04d}.pt"
                # Replaying an interrupted checkpoint group may replace an uncommitted adapter.
                with TemporaryDirectory(dir=root) as tmp:
                    pending = Path(tmp) / adapter.name
                    policy.save_adapter(pending)
                    pending.replace(adapter)
                print(f"Saved {adapter} after {policy.version} updates", flush=True)
            _checkpoint(root, policy, optimizer, guide, scorer, cuda)
    finally:
        scorer.close()

    final = root / f"adapter_group_{args.groups - 1:04d}.pt"
    summary = dict(**contract, status="completed", actual_updates=policy.version,
                   skipped_groups=args.groups - policy.version, oracle=scorer.stats,
                   adapter={"path": str(final), "sha256": sha256(final)})
    _write_json(root / "summary.json", summary)
    _write_json(root / "COMPLETED.json", {"summary": "summary.json", "sha256": sha256(root / "summary.json")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=config.EXTRA10_TARGETS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--receptor-dir", type=Path, default=config.EXTRA10_RECEPTOR_DIR)
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--hv-switch", type=int, default=384)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--exhaustiveness", type=int, default=1)
    p.add_argument("--docking-workers", type=int, default=8)
    p.add_argument("--docking-cpu", type=int, default=1)
    p.add_argument("--weights", nargs=3, type=float, default=[0.75, 0.20, 0.05])
    p.add_argument("--qed-threshold", type=float, default=0.5)
    p.add_argument("--sa-threshold", type=float, default=5.0)
    p.add_argument("--timeout-dock", type=int, default=60)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true", help="Restore the last committed group from a trusted run")
    train(p.parse_args())


if __name__ == "__main__":
    main()
