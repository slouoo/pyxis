"""Docking-guided AtomVGNN rationale selection and fine-tuning with optional Pyxis leaf gating."""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import rdBase

from benchmarks.baselines.run_graph_ga_plugin import CallBudgetDockingRun, plugin_docking_run
from benchmarks.baselines.zinc_docking import arguments, docking_fitness
from pyxis.search.delayed_utility import count_prefix_heavy_atoms
from pyxis.plugin.leaf_gate_plugin import MODES, PluginConfig, PyxisLeafGatePlugin


def decode_groups(model: Any, roots: Sequence[str], proposal_k: int,
                  batch_size: int) -> Iterator[tuple[str, list[str | None]]]:
    """Flatten sampled root slots into GPU batches, then restore each slot's completions."""
    requests = [root for root in roots for _ in range(proposal_k)]
    decoded: list[str | None] = []
    for start in range(0, len(requests), batch_size):
        chunk = requests[start:start + batch_size]
        outputs = model.decode(chunk)
        if len(outputs) != len(chunk):
            raise RuntimeError("AtomVGNN returned a different number of completions than requested")
        decoded.extend(outputs)
    for slot, root in enumerate(roots):
        start = slot * proposal_k
        yield root, decoded[start:start + proposal_k]


def optimize(args: argparse.Namespace, model: Any, run: CallBudgetDockingRun,
             vocab: Any, plugin: PyxisLeafGatePlugin) -> None:
    import torch
    from benchmarks.baselines.run_rationalerl import finetune, rationales, valid_mol, zinc_seeds

    seeds = zinc_seeds(args, min(160, run.remaining))
    records = run.score(seeds, stage="rationalerl_init", step=0)
    plugin.observe(records)
    # Use the same seed ranking and initial attachment sites in all three arms.
    hits = sorted((r for r in records if r["status"] == "ok"), key=docking_fitness, reverse=True)
    stats = {root: (0.0, 0) for hit in hits[:40] for root in rationales(hit["smiles"], vocab)}
    attempted = set(seeds)
    root_sizes = {root: count_prefix_heavy_atoms(root) for root in stats}
    epoch = empty_epochs = 0
    if run.remaining:
        if not stats:
            raise ValueError("The top docked ZINC seeds yielded no eligible attachment sites")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    while run.remaining:
        epoch += 1
        weights = [0.05 + total / max(n, 1) for total, n in stats.values()]
        sampled = random.choices(list(stats), weights=weights, k=min(args.roots_per_epoch, run.remaining))
        owners: dict[str, str] = {}
        with torch.no_grad(), rdBase.BlockLogs():
            for root, completions in decode_groups(model, sampled, args.proposal_k, args.batch_size):
                leaves = [s for s in completions if s and valid_mol(s, 6, 45) is not None]
                selected, _ = plugin.select_candidates(leaves, k_select=1, cur_step=epoch,
                                                       prefix_heavy_atoms=root_sizes[root], seen=attempted)
                for smi in selected:
                    owners[smi] = root
                    attempted.add(smi)  # Includes this epoch's queue and previous docking failures.
        if not owners:
            empty_epochs += 1
            if empty_epochs >= 20:
                raise RuntimeError("AtomVGNN produced no novel valid completions in 20 consecutive epochs")
            continue
        empty_epochs = 0
        scored = run.score(list(owners), stage="rationalerl", step=epoch)
        plugin.observe(scored)
        pool = []
        for rec in scored:
            smi = rec["input_smiles"]
            root = owners[smi]
            fitness = plugin.positive_fitness(rec, cur_step=epoch, prefix_heavy_atoms=root_sizes[root])
            total, n = stats[root]
            stats[root] = total + fitness, n + 1
            if rec["status"] == "ok":
                pool.append((fitness, root, smi))
        top = sorted(pool, reverse=True)[:math.ceil(0.3 * len(pool))]
        for _, _, smi in top[:4]:
            for root in rationales(smi, vocab):
                if root not in stats:
                    stats[root] = (0.0, 0)
                    root_sizes[root] = count_prefix_heavy_atoms(root)
        pairs = [(root, smi) for _, root, smi in top]
        updates = finetune(model, optimizer, pairs, vocab, args.batch_size) if pairs else 0
        print(f"[{run.arm}/{run.target}] epoch {epoch}, {run.calls}/{run.budget} calls, "
              f"{updates} training updates", flush=True)
    run.finish(method="RationaleRL_ICML2020", plugin_host="rationalerl", plugin_mode=args.mode,
               plugin_telemetry=plugin.get_telemetry(), epochs=epoch, proposal_k=args.proposal_k,
               roots_per_epoch=args.roots_per_epoch)


def main() -> None:
    parser = arguments(__doc__)
    parser.set_defaults(dock_workers=10)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--mode", choices=MODES, default="original")
    parser.add_argument("--arm-name")
    parser.add_argument("--proposal-k", type=int, help="Decodes per root (original 1, gated or coupled 12)")
    parser.add_argument("--roots-per-epoch", type=int, default=48)
    args = parser.parse_args()
    if args.proposal_k is None:
        args.proposal_k = 1 if args.mode == "original" else 12
    if min(args.batch_size, args.proposal_k, args.roots_per_epoch) < 1:
        parser.error("batch size, proposal count and roots per epoch must be positive")
    with plugin_docking_run(args, "rationalerl") as run:
        if run.completed:
            return
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        sys.path.insert(0, str(args.repo.resolve(strict=True)))
        import torch
        from fuseprop import AtomVGNN, common_atom_vocab

        random.seed(args.seed)
        np.random.seed(args.seed)
        rdBase.SeedRandomNumberGenerator(args.seed)
        torch.cuda.set_device(args.gpu)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        margs = argparse.Namespace(atom_vocab=common_atom_vocab, rnn_type="LSTM", hidden_size=400,
                                   embed_size=400, batch_size=args.batch_size, latent_size=20,
                                   depth=10, diter=3, dropout=0.0)
        model = AtomVGNN(margs).cuda()
        checkpoint = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(checkpoint[1] if isinstance(checkpoint, tuple) else checkpoint)
        plugin = PyxisLeafGatePlugin(PluginConfig(mode=args.mode, seed=args.seed, runtime_dir=args.runtime))
        optimize(args, model.eval(), run, common_atom_vocab, plugin)


if __name__ == "__main__":
    main()
