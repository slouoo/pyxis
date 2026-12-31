"""Launch with torchrun --nproc-per-node=6 pretrain_ddp.py --data-dir DATA."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from .model import SmilesGPT, SmilesGPTConfig
    from .tokenizer import SmilesTokenizer, identities
else:
    from model import SmilesGPT, SmilesGPTConfig
    from tokenizer import SmilesTokenizer, identities

SPLITS = ("train", "validation", "test")
GLOBAL_BATCH = 192
PEAK = 3e-4


def prepare(root: Path, paths: list[Path], limits: list[int | None]) -> None:
    if (root / "ready").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    tok = SmilesTokenizer.build_from_mothers_gz(paths[0], limit=limits[0])
    if len(tok) > 65536:
        raise ValueError("Vocabulary exceeds uint16 capacity")
    tok.save(root / "tokenizer.json")
    for split, path, limit in zip(SPLITS, paths, limits):
        folder = root / split
        folder.mkdir(exist_ok=True)
        offset = 0
        with (
            (folder / "tokens.u16").open("wb") as data,
            (folder / "offsets.u64").open("wb") as offsets,
        ):
            offsets.write(bytes(8))
            for smiles in identities(path, limit):
                ids = tok.encode(smiles)
                if len(ids) - 1 > 1024:
                    raise ValueError(f"Context exceeds 1024 in {path}: {smiles}")
                data.write(np.asarray(ids, dtype="<u2").tobytes())
                offset += len(ids)
                offsets.write(offset.to_bytes(8, "little"))
        if not offset:
            raise ValueError(f"Empty split {path}")
    (root / "ready").touch()


class Mothers:
    def __init__(self, folder: Path):
        self.tokens = np.memmap(folder / "tokens.u16", dtype="<u2", mode="r")
        self.offsets = np.memmap(folder / "offsets.u64", dtype="<u8", mode="r")
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.lengths)

    def batch(self, indices: np.ndarray, device: torch.device) -> torch.Tensor:
        rows = [
            torch.from_numpy(
                self.tokens[self.offsets[i] : self.offsets[i + 1]].astype(np.int64)
            )
            for i in indices
        ]
        return pad_sequence(rows, batch_first=True).to(device)

    def batches(self, seed: int) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self))
        for start in range(0, len(order), 4096):
            bucket = order[start : start + 4096]
            bucket[:] = bucket[self.lengths[bucket].argsort(kind="stable")]
        for start in rng.permutation(np.arange(0, len(order), GLOBAL_BATCH)):
            yield order[start : start + GLOBAL_BATCH]


def nll(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    targets = batch[:, 1:]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(batch[:, :-1])
        losses = F.cross_entropy(
            logits.transpose(1, 2), targets, reduction="none", ignore_index=0
        )
    return losses.sum(1) / targets.ne(0).sum(1)


@torch.no_grad()
def evaluate(
    model: SmilesGPT, data: Mothers, micro: int, rank: int, world: int
) -> float:
    model.eval()
    device = model.tok_emb.weight.device
    total = torch.zeros((), dtype=torch.float64, device=device)
    indices = np.arange(rank, len(data), world)
    for i in range(0, len(indices), micro):
        total += nll(model, data.batch(indices[i : i + micro], device)).double().sum()
    if world > 1:
        dist.all_reduce(total)
    result = total.item() / len(data)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite evaluation loss")
    return result


def learning_rate(step: int, steps: int) -> float:
    warm = max(1, round(steps * 0.05))
    if step <= warm:
        return PEAK * step / warm
    progress = (step - warm) / (steps - warm)
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * progress))


def sample_metrics(
    model: SmilesGPT, tok: SmilesTokenizer, train: set[str], count: int, seed: int
) -> dict[str, float]:
    """Uniqueness among valid samples, novelty among unique valid molecules."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    device = model.tok_emb.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    unique: set[str] = set()
    valid = 0
    eos_count = 0
    for start in range(0, count, 64):
        prefixes = torch.ones(
            (min(count - start, 64), 1), device=device, dtype=torch.long
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rows = model.generate_batch(prefixes, 255, generator=generator)
        for row in rows.tolist():
            eos_count += 2 in row
            if 2 not in row or 1 in row[1:] or 3 in row:
                continue
            smiles = tok.decode(row)
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is not None and mol.GetNumAtoms():
                valid += 1
                unique.add(Chem.MolToSmiles(mol, isomericSmiles=True))
    return dict(
        eos_rate_pct=100 * eos_count / count,
        validity_pct=100 * valid / count,
        uniqueness_pct=100 * len(unique) / max(valid, 1),
        novelty_pct=100 * len(unique - train) / max(len(unique), 1),
    )


def save_checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> None:
    micro = args.micro_batch_size
    if micro < 1 or GLOBAL_BATCH % (world * micro):
        raise ValueError("world_size * micro_batch_size must divide 192")
    accum = max(1, GLOBAL_BATCH // (world * micro))
    epochs = 1 if args.smoke else args.max_epochs
    if epochs < 1:
        raise ValueError("--max-epochs must be positive")
    limits = [2000, 500, 500] if args.smoke else [None] * 3
    paths = [args.data_dir / split / "mothers.jsonl.gz" for split in SPLITS]
    signature = [
        (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths
    ]
    key = hashlib.sha256(repr((1, signature, limits)).encode()).hexdigest()[:24]
    root = args.cache_dir / key
    out = args.output_dir / "smoke" if args.smoke else args.output_dir
    train_set: set[str] = set()
    if rank == 0:
        prepare(root, paths, limits)
        out.mkdir(parents=True, exist_ok=True)
        if args.eval_samples:
            train_set = set(identities(paths[0], limits[0]))
    if world > 1:
        dist.barrier()
    tok = SmilesTokenizer.load(root / "tokenizer.json")
    train, val, test = (Mothers(root / s) for s in SPLITS)
    torch.manual_seed(args.seed)
    model = SmilesGPT(SmilesGPTConfig(len(tok))).to(device)
    net = DDP(model, device_ids=[device.index]) if world > 1 else model
    torch.manual_seed(args.seed + rank)
    decay, exempt = [], []
    for p in model.parameters():
        (exempt if p.ndim == 1 or p is model.tok_emb.weight else decay).append(p)
    optimizer = torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1), dict(params=exempt, weight_decay=0.0)],
        lr=PEAK,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    steps = epochs * math.ceil(len(train) / GLOBAL_BATCH)
    step = stale = best_epoch = 0
    best = anchor = math.inf
    baseline = evaluate(model, val, micro, rank, world)
    if rank == 0:
        tok.save(out / "tokenizer.json")
        (out / "metrics.jsonl").write_text(
            json.dumps(dict(epoch=0, val_nll=baseline)) + "\n", encoding="utf8"
        )

    training_start = time.monotonic()
    for epoch in range(1, epochs + 1):
        epoch_start = time.monotonic()
        net.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        for indices in train.batches(args.seed + epoch):
            step += 1
            lr = learning_rate(step, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            # Every rank performs the same number of backwards, including the tail.
            local = indices[rank::world]
            rounds = min(accum, math.ceil(len(indices) / (world * micro)))
            for i in range(rounds):
                chunk = local[i * micro : (i + 1) * micro]
                batch = train.batch(chunk if len(chunk) else indices[:1], device)
                sync = world == 1 or i == rounds - 1
                with nullcontext() if sync else net.no_sync():
                    loss = nll(net, batch)[: len(chunk)].sum()
                    total += loss.detach()
                    # DDP averages gradients across ranks.
                    (loss * (world / len(indices))).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        if world > 1:
            dist.all_reduce(total)
        score = evaluate(model, val, micro, rank, world)
        improved = score < best
        if improved:
            best, best_epoch = score, epoch
        if anchor - score >= 1e-4:
            anchor, stale = score, 0
        else:
            stale += 1
        if rank == 0:
            metrics = dict(
                epoch=epoch,
                step=step,
                lr=lr,
                train_nll=total.item() / len(train),
                val_nll=score,
            )
            state = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                config=model.config.to_dict(),
                vocab=tok.vocab,
                **metrics,
            )
            save_checkpoint(out / "last.pt", state)
            if improved:
                save_checkpoint(out / "best.pt", state)
            if args.eval_samples:
                metrics.update(
                    sample_metrics(
                        model, tok, train_set, args.eval_samples, args.seed + epoch
                    )
                )
            now = time.monotonic()
            metrics.update(
                epoch_sec=now - epoch_start, elapsed_sec=now - training_start
            )
            with (out / "metrics.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(metrics), file=log)
            print(metrics, flush=True)
        if world > 1:
            dist.barrier()
        if epoch >= 12 and stale >= 4:
            break

    model.load_state_dict(
        torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model"]
    )
    test_score = evaluate(model, test, micro, rank, world)
    if rank == 0:
        summary = dict(
            best_epoch=best_epoch,
            epochs=epoch,
            baseline_val_nll=baseline,
            best_val_nll=best,
            test_nll=test_score,
            seed=args.seed,
            grad_accum=accum,
            parameters=sum(p.numel() for p in model.parameters()),
            split_sizes=dict(zip(SPLITS, map(len, (train, val, test)))),
        )
        (out / "SUMMARY.json").write_text(
            json.dumps(summary, indent=2), encoding="utf8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("smiles_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("smiles_pretrain"))
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument(
        "--eval-samples", type=int, default=0, help="Use 256 for epoch sampling"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=4))
    try:
        run(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
