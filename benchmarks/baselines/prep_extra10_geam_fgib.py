"""Blind Extra10 FGIB preparation. Run as a module with --stage dock, then train."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

from pyxis.config import EXTRA10_TARGETS, SERVER_FRAGMENT_MORL


@contextmanager
def atomic_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sample_zinc(args):
    from rdkit import Chem

    with (args.geam_source / "data/zinc250k.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [row["smiles"].strip() for row in csv.DictReader(f)]
    indices = list(range(len(rows)))
    random.Random(args.sample_seed).shuffle(indices)
    selected = {}
    for i in indices:
        mol = Chem.MolFromSmiles(rows[i])
        if mol is None or not mol.GetNumAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            continue
        selected[Chem.MolToSmiles(mol, isomericSmiles=True)] = None
        if len(selected) == args.n_mols:
            return list(selected)
    raise ValueError(f"Only {len(selected)} unique valid molecules available")


def read_records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_records(path, records):
    with atomic_output(path) as tmp, tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, allow_nan=False) + "\n")


def dock(args, path):
    from benchmarks.baselines.common_dock import ParallelQVinaScorer, compute_geam_mood_reward

    # The journal includes failures so a restart never substitutes extra molecules.
    journal = path.with_suffix(".jsonl.partial")
    if path.exists():
        records = read_records(path)
        if len(records) >= args.n_mols or (
            records and records[-1].get("attempted_total") == args.n_mols
        ):
            if any(r.get("sample_seed", args.sample_seed) != args.sample_seed for r in records):
                raise ValueError("Existing docking output uses another sample seed")
            return
    else:
        records = []
    if journal.exists():
        records = read_records(journal)
    sample = sample_zinc(args)
    done = {r["smiles"]: r for r in records}
    if len(done) != len(records) or done.keys() - set(sample):
        raise ValueError("Existing docking records do not match the requested ZINC sample")
    pending = [s for s in sample if s not in done]
    if pending:
        os.environ["BENCHMARK5_RUNTIME"] = str(args.runtime)
        with closing(ParallelQVinaScorer(
            target=args.target, workers=args.workers, docking_cpu=1, docking_seed=42
        )) as scorer:
            for start in range(0, len(pending), 128):
                batch = pending[start:start + 128]
                results = scorer.score_batch(batch)
                if len(results) != len(batch):
                    raise RuntimeError("Incomplete docking batch")
                for smi, rec in zip(batch, results):
                    rec["sample_seed"] = args.sample_seed
                    if rec["status"] == "ok":
                        rec["fgib_reward"] = compute_geam_mood_reward(
                            rec["docking_affinity"], rec["qed"], rec["sa_desirability"]
                        )
                    done[smi] = rec
                write_records(journal, done.values())
    successful = [done[s] for s in sample if done[s]["status"] == "ok"]
    if not successful:
        raise RuntimeError(f"All docking attempts failed. See {journal}")
    successful[-1]["attempted_total"] = len(sample)
    write_records(path, successful)
    journal.unlink(missing_ok=True)


def build_vocab(model, loader, device, size):
    import numpy as np
    import torch
    from rdkit import Chem
    from utils_fgib.utils import get_sanitize_error_frags

    weights, props = defaultdict(list), defaultdict(list)
    model.eval()
    with torch.no_grad():
        for graph, value in loader:
            w = model(graph.to(device), get_w=True).reshape(-1)
            for frag, weight in zip(graph[0].frags, w):
                weights[frag].append(weight.item())
                props[frag].append(value.item())
    for frag in get_sanitize_error_frags(weights):
        del weights[frag]
    scores = []
    for frag, ws in weights.items():
        num_atoms = Chem.MolFromSmiles(frag).GetNumAtoms()
        score = (np.array(props[frag]) * np.array(ws)).mean() / np.sqrt(num_atoms)
        scores.append((frag, score))
    return sorted(scores, key=lambda pair: pair[1], reverse=True)[:size]


def train(args, path):
    started = time.perf_counter()
    sys.path.insert(0, str(args.geam_source.resolve()))
    import numpy as np
    import torch
    from torch_geometric.loader import DataLoader
    from model.fgib import FGIB
    from utils_fgib.data import get_graph

    random.seed(args.sample_seed)
    np.random.seed(args.sample_seed % 2**32)
    torch.manual_seed(args.sample_seed)
    device = torch.device(f"cuda:{args.gpu_id}" if args.gpu_id >= 0 else "cpu")
    records = [r for r in read_records(path) if r["status"] == "ok"]
    if any(r.get("sample_seed", args.sample_seed) != args.sample_seed for r in records):
        raise ValueError("Docking and training sample seeds differ")
    pairs = []
    for idx, rec in enumerate(records):
        graph = get_graph(rec["smiles"], idx=idx)
        if graph is not None:
            pairs.append((graph, float(rec["fgib_reward"])))
    if len(pairs) < 2:
        raise ValueError("Need at least two usable graphs for training and validation")
    random.Random(args.sample_seed).shuffle(pairs)
    split = int(0.9 * len(pairs))
    training, validation = pairs[:split], pairs[split:]
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False)
    model = FGIB(device=device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
    checkpoint = args.out_dir / "ckpt" / f"{args.target}.pt"
    # Keep the CLI mapping safe for GEAM's default weights-only torch.load.
    saved_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    best = math.inf
    for epoch in range(args.epochs):
        model.train()
        for graph, value in train_loader:
            optimizer.zero_grad()
            pred, kl, _ = model(graph.to(device))
            mse = torch.nn.functional.mse_loss(pred, value.to(device).float().reshape_as(pred))
            (mse + args.beta * kl).backward()
            optimizer.step()
        model.eval()
        squared_error = 0.0
        with torch.no_grad():
            for graph, value in val_loader:
                pred, _, _ = model(graph.to(device))
                squared_error += (pred.flatten() - value.to(device).float().flatten()).square().sum().item()
        val_mse = squared_error / len(validation)
        if not math.isfinite(val_mse):
            raise FloatingPointError(f"Nonfinite validation MSE at epoch {epoch + 1}")
        scheduler.step(val_mse)
        if val_mse < best:
            best = val_mse
            with atomic_output(checkpoint) as tmp:
                torch.save({"state_dict": model.state_dict(), "args": saved_args,
                            "best_val_mse": best}, tmp)

    model.load_state_dict(torch.load(checkpoint, map_location=device)["state_dict"])
    vocab = build_vocab(model, DataLoader(training, batch_size=1), device, args.vocab_size)
    with atomic_output(args.out_dir / "data" / f"{args.target}.txt") as tmp:
        tmp.write_text("".join(f"{frag},{score}\n" for frag, score in vocab), encoding="utf-8")
    summary = {
        "target": args.target, "sample_seed": args.sample_seed, "n_mols": args.n_mols,
        "n_ok": len(records), "n_graphs": len(pairs), "n_train": len(training),
        "n_val": len(validation), "best_val_mse": best, "vocab_size": len(vocab),
        "elapsed_seconds": time.perf_counter() - started,
    }
    with atomic_output(args.out_dir / "meta" / f"{args.target}_fgib_summary.json") as tmp:
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dock", "train"), required=True)
    parser.add_argument("--target", choices=EXTRA10_TARGETS, required=True)
    parser.add_argument("--geam-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-mols", type=int, default=4096)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1e-5)
    parser.add_argument("--vocab-size", type=int, default=300)
    args = parser.parse_args()
    if min(args.n_mols, args.workers, args.epochs, args.batch_size, args.vocab_size) < 1:
        parser.error("Molecule, worker, epoch, batch and vocabulary counts must be positive")
    path = args.out_dir / "docked" / f"{args.target}_zinc{args.n_mols}.jsonl"
    if args.stage == "dock":
        dock(args, path)
    else:
        train(args, path)


if __name__ == "__main__":
    main()
