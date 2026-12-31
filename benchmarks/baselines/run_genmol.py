"""GenMol fragment-masking diffusion guided by Benchmark5 docking fitness."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from benchmarks.baselines.extra_pool import DockingRun
from benchmarks.baselines.zinc_docking import docking_fitness
from pyxis.config import ALL_BENCHMARK_TARGETS, SERVER_FRAGMENT_MORL


def canonical(smi):
    if not isinstance(smi, str) or not smi:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not 5 <= mol.GetNumHeavyAtoms() <= 45:
            return None
        if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            return None
        return Chem.MolToSmiles(mol)


def add_unseen(batch, samples, seen, limit):
    for sample in samples:
        smi = canonical(sample)
        if smi is not None and smi not in seen:
            seen.add(smi)
            batch.append(smi)
            if len(batch) == limit:
                break


def evolve(args, sampler, run):
    seen, fitness = set(), {}

    def score(batch, stage, step):
        records = run.score(batch, stage=stage, step=step)
        for smi, rec in zip(batch, records):
            fitness[smi] = docking_fitness(rec)

    batch = []
    size = min(args.init_size, run.remaining)
    for _ in range(4):
        samples = sampler.de_novo_generation(num_samples=args.init_size, softmax_temp=1.2, randomness=2.0)
        add_unseen(batch, samples, seen, size)
        if len(batch) == size:
            break
    score(batch, stage="genmol_init", step=0)

    gen = 0
    while run.remaining:
        gen += 1
        size = min(args.gen_size, run.remaining)
        parents = sorted(fitness, key=fitness.get, reverse=True)[:args.pop_size]
        weights = range(len(parents), 0, -1)
        mutation_goal = int(0.85 * size + random.random())
        batch = []
        stalls = 0
        while parents and len(batch) < mutation_goal and stalls < 12:
            parent = random.choices(parents, weights=weights, k=1)[0]
            try:
                child = sampler.mask_modification(parent, softmax_temp=1.2, randomness=2.0)
            except Exception:  # Some valid SMILES cannot be encoded as SAFE.
                stalls += 1
                continue
            before = len(batch)
            add_unseen(batch, [child], seen, mutation_goal)
            stalls = stalls + 1 if len(batch) == before else 0

        stalls = 0
        while len(batch) < size and stalls < 4:
            before = len(batch)
            samples = sampler.de_novo_generation(num_samples=24, softmax_temp=1.2, randomness=2.0)
            add_unseen(batch, samples, seen, size)
            stalls = stalls + 1 if len(batch) == before else 0
        if not batch:
            raise RuntimeError(f"GenMol produced no new valid molecules in generation {gen}")
        score(batch, stage="genmol", step=gen)
    run.finish(method="GenMol_ICML2025", generations=gen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", choices=ALL_BENCHMARK_TARGETS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--init-size", type=int, default=128)
    parser.add_argument("--pop-size", type=int, default=64)
    parser.add_argument("--gen-size", type=int, default=96)
    parser.add_argument("--dock-workers", type=int, default=16)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if min(args.init_size, args.pop_size, args.gen_size) < 1:
        parser.error("Initial pool, population and generation sizes must be positive")

    with DockingRun(root=args.output_root, arm="genmol", target=args.target, seed=args.seed,
                    budget=args.budget, workers=args.dock_workers, runtime=args.runtime,
                    python=args.python) as run:
        if run.completed:
            return
        import torch
        from genmol.sampler import Sampler

        torch.cuda.set_device(args.gpu)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        sampler = Sampler(str(args.ckpt))
        sampler.model.to(f"cuda:{args.gpu}")
        sampler.mdlm.to_device(sampler.model.device)
        evolve(args, sampler, run)


if __name__ == "__main__":
    main()
