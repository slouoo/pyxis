"""Run the official MOOD sampler against the shared Benchmark5 docking oracle."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from benchmarks.baselines.extra_pool import DockingRun

if TYPE_CHECKING:
    import numpy as np
    import torch


# Target order and weights are documented in MOOD/config/sample.yaml.
WEIGHT_X = {"parp1": 0.5, "fa7": 0.4, "5ht1b": 0.6, "braf": 0.7, "jak2": 0.6}


def training_atom_counts(zinc_csv: Path, validation_indices: Path, max_nodes: int) -> np.ndarray:
    """Read one heavy-atom count per MOOD training row, in the original CSV order."""
    import numpy as np
    from rdkit import Chem

    held_out = set(json.loads(validation_indices.read_text(encoding="utf-8")))
    counts = []
    with zinc_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        for index, row in enumerate(rows):
            if index in held_out:
                continue
            # Counting atoms only requires the SMILES connectivity.
            mol = Chem.MolFromSmiles(row["smiles"].strip(), sanitize=False)
            if mol is None:
                raise ValueError(f"Invalid ZINC SMILES at row index {index}")
            count = mol.GetNumHeavyAtoms()
            if not 1 <= count <= max_nodes:
                raise ValueError(f"ZINC row {index} has {count} heavy atoms (maximum {max_nodes})")
            counts.append(count)
    if not counts:
        raise ValueError(f"No ZINC training molecules in {zinc_csv}")
    return np.asarray(counts, dtype=np.int64)


def sample_flags(counts: np.ndarray, batch_size: int, max_nodes: int, device: torch.device) -> torch.Tensor:
    import numpy as np
    import torch

    # MOOD init_flags draws training rows with replacement. In each connected ZINC
    # graph, the bonded heavy atoms occupy the leading nodes, followed by zero padding.
    indices = np.random.randint(0, len(counts), batch_size)
    sizes = torch.as_tensor(counts[indices], device=device)
    return (torch.arange(max_nodes, device=device) < sizes[:, None]).to(torch.float32)


def sample_batch(sampler, model_x, model_adj, flags, regressor):
    from sde import VESDE

    # Upstream rebuilds the VE schedule on CPU at each batch, then indexes it
    # with CUDA timesteps. Transfer that table once, preserving its exact values.
    rebuild = VESDE.change_discreteization_steps

    def rebuild_on_device(sde, steps):
        rebuild(sde, steps)
        sde.discrete_sigmas = sde.discrete_sigmas.to(flags.device)

    with patch.object(VESDE, "change_discreteization_steps", rebuild_on_device):
        return sampler(model_x, model_adj, flags, regressor)


def decode_smiles(x: torch.Tensor, adj: torch.Tensor, dataset: str) -> list[str]:
    import torch
    from rdkit import rdBase
    from utils.graph_utils import quantize_mol
    from utils.mol_utils import gen_mol, mols_to_smiles

    # gen_mol expects single/double/triple/no-bond channels, and a virtual atom channel.
    bond_types = (quantize_mol(adj) - 1) % 4
    bonds = torch.nn.functional.one_hot(torch.from_numpy(bond_types), num_classes=4).permute(0, 3, 1, 2)
    atoms = (x > 0.5).long()
    atoms = torch.cat((atoms, 1 - atoms.sum(dim=-1, keepdim=True)), dim=-1)
    # MOOD repairs valence and sanitizes the largest component before MolToSmiles
    # produces its canonical isomeric SMILES. Intermediate valence warnings are expected.
    with rdBase.BlockLogs():
        mols, _ = gen_mol(atoms, bonds, dataset)
        return mols_to_smiles(mols)


def run_target(args: argparse.Namespace) -> None:
    with DockingRun(root=args.output_root, arm="mood", target=args.target, seed=args.seed,
                    budget=args.budget, workers=args.dock_workers, python=args.python,
                    runtime=args.runtime) as run:
        if run.completed:
            print(f"[mood/{args.target}] Already completed at {run.directory}", flush=True)
            return

        repo = args.mood_repo.resolve()
        sys.path.insert(0, str(repo))
        import torch
        import yaml
        from easydict import EasyDict
        from utils.loader import load_model_from_ckpt, load_sampling_fn, load_seed
        from utils.regressor_utils import load_regressor_from_ckpt

        torch.cuda.set_device(args.gpu)  # The upstream solver also allocates on bare 'cuda'.
        device = torch.device("cuda", args.gpu)
        devices = [args.gpu]  # MOOD's model loaders take a list of CUDA indices.
        config = EasyDict(yaml.safe_load((repo / "config/sample.yaml").read_text(encoding="utf-8")))
        config.model.prop.ckpt = f"prop_{args.target}"
        config.model.prop.weight_x = WEIGHT_X[args.target]
        config.sample.num_samples = args.batch_size

        ckpts = repo / "checkpoints" / config.data.data
        # The official checkpoints include pickled EasyDict training configurations.
        diff = torch.load(ckpts / f"{config.model.diff.ckpt}.pth", map_location="cpu", weights_only=False)
        prop = torch.load(ckpts / f"{config.model.prop.ckpt}.pth", map_location="cpu", weights_only=False)
        load_seed(args.seed)
        model_x = load_model_from_ckpt(diff["params_x"], diff["x_state_dict"], devices)
        model_adj = load_model_from_ckpt(diff["params_adj"], diff["adj_state_dict"], devices)
        regressor = load_regressor_from_ckpt(prop["params"], prop["state_dict"], devices).eval()
        train = diff["model_config"]
        sample = load_sampling_fn(train, config.model.diff, config.model.prop, config.sample, devices)
        max_nodes = train.data.max_node_num
        counts = training_atom_counts(args.zinc_csv, repo / "data/valid_idx_zinc250k.json", max_nodes)
        print(f"[mood/{args.target}] {device}, {len(counts)} ZINC training molecules, "
              f"batch_size={args.batch_size}, weight_x={config.model.prop.weight_x}", flush=True)

        seen = set()
        step = 0
        while run.remaining:
            step += 1
            flags = sample_flags(counts, args.batch_size, max_nodes, device)
            x, adj = sample_batch(sample, model_x, model_adj, flags, regressor)
            new_smiles = []
            for smi in decode_smiles(x, adj, train.data.data):
                if smi and smi not in seen:
                    seen.add(smi)
                    new_smiles.append(smi)
            print(f"[mood/{args.target}] batch {step} yielded {len(new_smiles)} new canonical SMILES, "
                  f"{run.remaining} successful dockings still needed", flush=True)
            run.score(new_smiles, stage="mood_sample", step=step)
        run.finish(method="MOOD_ICML2023", weight_x=config.model.prop.weight_x,
                   ood=config.sample.ood, batches=step)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mood-repo", type=Path, required=True)
    parser.add_argument("--zinc-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", choices=WEIGHT_X, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dock-workers", type=int, default=28)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if min(args.budget, args.batch_size, args.dock_workers) < 1:
        parser.error("--budget, --batch-size and --dock-workers must be positive")
    if args.gpu < 0:
        parser.error("--gpu must be a nonnegative CUDA device index")
    run_target(args)


if __name__ == "__main__":
    main()
