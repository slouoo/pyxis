"""The GEAM graph operators and bounded elite stores shared by the SMILES runners."""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from pyxis.config import ALL_BENCHMARK_TARGETS, BENCHMARK5_TARGETS, SERVER_FRAGMENT_MORL

GEAM_SOURCE = SERVER_FRAGMENT_MORL.parent / "GEAM-source"
HF_SCORER = Path(os.environ.get("PYXIS_GEAM_PYTHON", "python"))


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=ALL_BENCHMARK_TARGETS, default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--geam-source", type=Path, default=GEAM_SOURCE)
    parser.add_argument("--oracle-python", type=Path, default=HF_SCORER)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--dock-workers", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def initialize(seed):
    RDLogger.DisableLog("rdApp.*")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    threads = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EliteQueue:
    def __init__(self, capacity):
        self.capacity = capacity
        self.scores = {}

    def add(self, records):
        for r in records:
            if r["status"] == "ok":
                self.scores[r["smiles"]] = r["search_reward"]
        self.scores = dict(sorted(self.scores.items(), key=lambda x: (-x[1], x[0]))[:self.capacity])


def rank_weights(n, coefficient):
    return 1.0 / (coefficient * n + np.arange(n))


class GraphExpert:
    def __init__(self, root, mutation_rate):
        root = Path(root).resolve(strict=True)
        # The authoritative checkout may be read-only. Suppress bytecode writes there.
        old = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            sys.path.insert(0, str(root))
            from utils_ga import crossover, mutate
        finally:
            sys.dont_write_bytecode = old
        if Path(crossover.__file__).resolve().parent != root / "utils_ga":
            raise ImportError("The graph operators resolved outside the specified GEAM checkout")
        self.crossover, self.mutate = crossover.crossover, mutate.mutate
        self.mutation_rate = mutation_rate
        self.hashes = {p.name: sha256(p) for p in (Path(crossover.__file__), Path(mutate.__file__))}

    def children(self, parents, n):
        if len(parents) < 2:
            return []
        mols = [Chem.MolFromSmiles(s) for s in parents]
        children = {}
        for _ in range(n * 8):
            a, b = random.choices(mols, k=2)
            child = self.crossover(Chem.Mol(a), Chem.Mol(b))
            if child is None:
                continue
            child = self.mutate(child, self.mutation_rate)
            if child is not None:
                children[Chem.MolToSmiles(child, isomericSmiles=True)] = None
                if len(children) == n:
                    break
        return list(children)
