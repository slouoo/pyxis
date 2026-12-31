"""Train official RxnFlow against the budgeted Benchmark5 docking oracle."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks.baselines.extra_pool import DockingRun
from benchmarks.baselines.zinc_docking import docking_fitness
from pyxis.config import BENCHMARK5_TARGETS, SERVER_FRAGMENT_MORL


class _BudgetDone(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rxnflow-repo", type=Path, required=True)
    parser.add_argument("--env-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", choices=BENCHMARK5_TARGETS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--dock-workers", type=int, default=20)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    repo = args.rxnflow_repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    import torch
    from rxnflow import Config, RewardFunction, RxnFlowTrainer
    from rxnflow.config import parse_distribution

    class DockingReward(RewardFunction):
        objectives = ("docking_qed_sa",)

        def __init__(self, run):
            self.docking = run
            self.cache: dict[str, float] = {}
            self.step = 0

        def score(self, smiles_list, cond_list=None):
            self.step += 1
            unseen = list(dict.fromkeys(s for s in smiles_list if s not in self.cache))
            if unseen:
                records = self.docking.score(unseen, stage="rxnflow", step=self.step)
                # DockingRun returns an ordered prefix when the final batch fills the budget.
                for smiles, record in zip(unseen, records):
                    self.cache[smiles] = docking_fitness(record)
            if self.docking.remaining == 0:
                raise _BudgetDone
            return np.asarray([self.cache[s] for s in smiles_list], dtype=np.float32).reshape(-1, 1)

    with DockingRun(root=args.output_root, arm="rxnflow", target=args.target, seed=args.seed,
                    budget=args.budget, workers=args.dock_workers, python=args.python,
                    runtime=args.runtime) as run:
        if run.completed:
            return
        config = Config.from_file(repo / "configs/qed.yaml")
        config.env_dir = str(args.env_dir.resolve())
        config.reward.beta = parse_distribution("32")
        torch.cuda.set_device(args.gpu)
        reward = DockingReward(run)
        trainer = RxnFlowTrainer(
            config, reward, seed=args.seed, device=f"cuda:{args.gpu}", num_workers=0,
            output_dir=run.directory.parent / f"training-{time.time_ns()}",
        )
        try:
            trainer.run(10000)
        except _BudgetDone:
            pass
        run.finish(method="RxnFlow_ICLR2025", steps=reward.step)


if __name__ == "__main__":
    main()
