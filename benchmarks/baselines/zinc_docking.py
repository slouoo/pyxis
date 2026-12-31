"""Shared ZINC inputs, Morgan fingerprints and fitness for the CPU docking searches."""
from __future__ import annotations

import argparse
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem

from benchmarks.baselines.run_graph_ga import load_zinc_smiles
from pyxis.config import ALL_BENCHMARK_TARGETS, SERVER_FRAGMENT_MORL


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--zinc-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", choices=ALL_BENCHMARK_TARGETS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--dock-workers", type=int, default=16)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    return parser


def shuffled_zinc(path):
    smiles = load_zinc_smiles(path, max_rows=sys.maxsize)
    random.shuffle(smiles)
    return smiles


def docking_fitness(rec):
    if rec["status"] != "ok":
        return 0.0
    activity = max(0.0, -rec["docking_affinity"] / 20.0)
    return activity * rec["qed"] * max(0.0, (10.0 - rec["sa_raw"]) / 9.0)


try:
    from rdkit.Chem import rdFingerprintGenerator

    _generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _morgan_bits = _generator.GetFingerprintAsNumPy
except (ImportError, AttributeError):
    from rdkit import DataStructs
    from rdkit.Chem import AllChem

    def _morgan_bits(mol):
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        bits = np.empty(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fingerprint, bits)
        return bits


@lru_cache(maxsize=65_536)
def _packed_fp(smiles):
    bits = _morgan_bits(Chem.MolFromSmiles(smiles))
    return np.packbits(bits)


def fingerprints(smiles):
    return np.unpackbits(np.stack([_packed_fp(s) for s in smiles]), axis=1)
