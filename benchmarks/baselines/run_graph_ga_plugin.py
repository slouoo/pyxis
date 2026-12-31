"""Jensen Graph GA with a pluggable leaf selector under a fixed Benchmark5 oracle-call budget."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from itertools import chain
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from benchmarks.baselines.extra_pool import DockingRun
from benchmarks.baselines.run_graph_ga import GEAM_SOURCE, load_zinc_smiles
from benchmarks.baselines.zinc_docking import arguments
from pyxis.plugin.leaf_gate_plugin import (
    MODES, PluginConfig, PyxisLeafGatePlugin, canonical_smiles, compute_mol_descriptors,
)


class CallBudgetDockingRun(DockingRun):
    """Plugin hosts charge the daemon's unique calls, including docking failures."""

    @property
    def remaining(self) -> int:
        # DockingRun.score consults this before every dispatch, including its last partial batch.
        return self.budget - self.calls


@contextmanager
def plugin_docking_run(args: argparse.Namespace, host: str) -> Iterator[CallBudgetDockingRun]:
    arm = args.arm_name or f"{host}_{args.mode}"
    run = CallBudgetDockingRun(root=args.output_root, arm=arm, target=args.target, seed=args.seed,
                               budget=args.budget, workers=args.dock_workers, runtime=args.runtime,
                               python=args.python)
    with ExitStack() as stack:
        if not run.summary_path.is_file():
            try:
                stack.enter_context(run)
            except ValueError:
                # Another worker may have atomically published a completed call-budget pool.
                if not run.summary_path.is_file():
                    raise
        if run.summary_path.is_file():
            summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
            stats = summary["stats"]
            if (summary["status"] != "completed" or stats["docking_calls"] != run.budget
                    or summary.get("plugin_mode") != args.mode or summary.get("plugin_host") != host):
                raise ValueError(f"Existing run has a different protocol or arm: {run.directory}")
            with run.scores_path.open(encoding="utf-8") as scores:
                if sum(1 for line in scores if line.strip()) != stats["docking_successes"]:
                    raise ValueError(f"Incomplete score file: {run.scores_path}")
            run.calls = stats["docking_calls"]
            run.completed = True
        yield run


def initial_population(zinc_csv: Path, count: int, seed: int) -> list[str]:
    zinc = load_zinc_smiles(zinc_csv, max_rows=50000)
    # Start with the paper runner's seeded sample. Fill duplicate or invalid slots from ZINC.
    draws = random.Random(seed).sample(zinc, min(count, len(zinc)))
    seeds: dict[str, None] = {}
    for raw in chain(draws, zinc):
        smi = canonical_smiles(raw)
        if smi is not None:
            seeds[smi] = None
        if len(seeds) == count:
            return list(seeds)
    raise ValueError(f"ZINC supplied only {len(seeds)} unique valid seeds for {count} slots")


def offspring(reproduce: Callable[..., Chem.Mol | None], parents: list[Chem.Mol], fitness: list[float],
              count: int, seen: set[str], runtime: Path | None = None) -> list[str]:
    children: dict[str, None] = {}
    for _ in range(max(256, 32 * count)):
        try:
            child = reproduce(parents, fitness, 0.1)
            if child is None:
                continue
            Chem.SanitizeMol(child)
            if not 8 <= child.GetNumHeavyAtoms() <= 60 or any(a.GetAtomicNum() == 0 for a in child.GetAtoms()):
                continue
            smi = Chem.MolToSmiles(child, canonical=True, isomericSmiles=True)
        except (ValueError, RuntimeError, IndexError, OverflowError):
            continue
        if smi in seen or smi in children or compute_mol_descriptors(smi, runtime) is None:
            continue
        children[smi] = None
        if len(children) == count:
            return list(children)
    raise RuntimeError(f"GA reproduction yielded only {len(children)} of {count} unique unseen offspring")


def optimize(args: argparse.Namespace, run: CallBudgetDockingRun, reproduce: Callable[..., Chem.Mol | None],
             plugin: PyxisLeafGatePlugin) -> None:
    seeds = initial_population(args.zinc_csv, min(args.population_size, run.remaining), args.seed)
    records = run.score(seeds, stage="graph_ga_init", step=0)
    plugin.observe(records)
    attempted = set(seeds)
    population = [r for r in records if r["status"] == "ok"]
    gen = 0
    while run.remaining:
        if not population:
            raise RuntimeError("Graph GA needs a successfully docked parent to reproduce")
        gen += 1
        need = min(args.offspring_per_gen, run.remaining)
        parents = [Chem.MolFromSmiles(r["smiles"]) for r in population]
        # Revalue incumbents at the same depth as their offspring when the penalty increases.
        weights = [plugin.positive_fitness(r, cur_step=gen) for r in population]
        proposals = offspring(reproduce, parents, weights, need * args.oversample_k, attempted, plugin.runtime)
        selected, _ = plugin.select_candidates(proposals, k_select=need, cur_step=gen, seen=attempted)
        records = run.score(selected, stage="graph_ga", step=gen)
        attempted.update(selected)
        plugin.observe(records)
        ranked = list(zip(weights, population))
        ranked.extend((plugin.positive_fitness(r, cur_step=gen), r) for r in records if r["status"] == "ok")
        ranked.sort(key=lambda item: item[0], reverse=True)
        population = [r for _, r in ranked[:args.population_size]]
        print(f"[{run.arm}/{run.target}] generation {gen}, {run.calls}/{run.budget} calls", flush=True)
    run.finish(method="GraphGA_Jensen2019", plugin_host="graph_ga", plugin_mode=args.mode,
               plugin_telemetry=plugin.get_telemetry(), generations=gen, oversample_k=args.oversample_k,
               population_size=args.population_size, offspring_per_gen=args.offspring_per_gen)


def main() -> None:
    parser = arguments(__doc__)
    parser.set_defaults(dock_workers=14)
    parser.add_argument("--geam-source", type=Path, default=GEAM_SOURCE)
    parser.add_argument("--mode", choices=MODES, default="original")
    parser.add_argument("--arm-name")
    parser.add_argument("--oversample-k", type=int, help="Proposals per slot (original 1, gated or coupled 8)")
    parser.add_argument("--offspring-per-gen", type=int, default=64)
    parser.add_argument("--population-size", type=int, default=100)
    args = parser.parse_args()
    if args.oversample_k is None:
        args.oversample_k = 1 if args.mode == "original" else 8
    if min(args.oversample_k, args.offspring_per_gen, args.population_size) < 1:
        parser.error("oversampling, offspring and population sizes must be positive")
    with plugin_docking_run(args, "graph_ga") as run:
        if run.completed:
            return
        sys.path.insert(0, str(args.geam_source.resolve(strict=True)))
        import utils_ga.ga as ga_ops

        random.seed(args.seed)
        np.random.seed(args.seed)
        rdBase.SeedRandomNumberGenerator(args.seed)
        plugin = PyxisLeafGatePlugin(PluginConfig(mode=args.mode, seed=args.seed, runtime_dir=args.runtime,
                                                  full_penalty_from_step=6 if args.mode == "pyxis_plugin" else 4))
        optimize(args, run, ga_ops.reproduce, plugin)


if __name__ == "__main__":
    main()
