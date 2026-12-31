"""Authoritative parallel QVina02 + QED + SA scorer shared across baseline reproductions.

Uses the exact same `fragment_morl/runtime/utils/docking/docking_utils.py` (`DockingVina`,
receptors, pocket boxes, `qvina02`, `exhaustiveness=1`, `seed=42`) and `utils/chem_utils.py`
(`get_qed`, `get_sa`) as StereoLinkGPT so every method is benchmarked under an identical oracle.

Can be imported directly (inside the `geam` conda env) OR run as a persistent JSONL
stdin/stdout scoring daemon for isolated Python environments (e.g., `envs/reinvent4`).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

from pyxis.config import EXTRA10_TARGETS, SERVER_FRAGMENT_MORL, get_extra10_target_geometry

RDLogger.DisableLog("rdApp.*")

_WORKER_PREDICTOR = None
_WORKER_TARGET = None
_WORKER_GET_QED = None
_WORKER_GET_SA = None
_WORKER_TMPDIR = None


def _worker_init(target: str, docking_cpu: int, docking_seed: int) -> None:
    global _WORKER_PREDICTOR, _WORKER_TARGET, _WORKER_GET_QED, _WORKER_GET_SA, _WORKER_TMPDIR
    # Redirect worker stdout to stderr so DockingVina printouts never corrupt JSONL daemon stdout
    sys.stdout = sys.stderr
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    RDLogger.DisableLog("rdApp.*")
    runtime = Path(os.environ.get("BENCHMARK5_RUNTIME", SERVER_FRAGMENT_MORL / "runtime")).resolve()
    # chem_utils imports its bundled sascorer as a top-level module.
    sys.path[:0] = [str(runtime), str(runtime / "utils")]
    from pyxis.docking.chem_utils import get_qed, get_sa
    from pyxis.docking.docking_utils import DockingVina

    _WORKER_TARGET = target
    _WORKER_GET_QED = get_qed
    _WORKER_GET_SA = get_sa
    # Preload sascorer table once per worker
    sa_mod = get_sa.__globals__.get("sascorer")
    if sa_mod is not None and getattr(sa_mod, "_fscores", None) is None:
        sa_mod.readFragmentScores()

    pred = DockingVina(target)
    if target in EXTRA10_TARGETS:
        geom = get_extra10_target_geometry(target)
        pred.protein = target
        pred.receptor_file = geom["receptor_file"]
        pred.box_center = tuple(geom["box_center"])
        pred.box_size = tuple(geom["box_size"])
    RDLogger.DisableLog("rdApp.*")
    # Use an isolated per-worker temp directory so concurrent workers never collide
    old_tmp = pred.temp_dir
    _WORKER_TMPDIR = tempfile.mkdtemp(prefix=f"b5dock_{target}_{os.getpid()}_")
    Finalize(None, shutil.rmtree, args=(_WORKER_TMPDIR,), kwargs={"ignore_errors": True}, exitpriority=0)
    pred.temp_dir = _WORKER_TMPDIR
    try:
        if old_tmp and os.path.isdir(old_tmp):
            os.rmdir(old_tmp)
    except OSError:
        pass
    pred.num_cpu_dock = docking_cpu
    pred.num_sub_proc = 1
    pred.seed = docking_seed
    pred.exhaustiveness = 1
    pred.timeout_gen3d = 30
    pred.timeout_dock = 60
    _WORKER_PREDICTOR = pred


def compute_geam_mood_reward(docking_affinity: float, qed: float, sa_desirability: float) -> float:
    """Standard GEAM/MOOD multi-objective product reward: clip(-DS, 0, 20)/20 * QED * SA_norm."""
    act_norm = min(20.0, max(0.0, -float(docking_affinity))) / 20.0
    return float(act_norm * float(qed) * float(sa_desirability))


def _score_one(smiles: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    valid = mol is not None and mol.GetNumAtoms() > 0 and all(a.GetAtomicNum() > 0 for a in mol.GetAtoms())
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if valid else None
    rec: dict[str, Any] = {
        "smiles": canonical,
        "input_smiles": smiles,
        "status": "invalid",
        "activity": None,
        "docking_affinity": None,
        "qed": None,
        "sa_raw": None,
        "sa_desirability": None,
        "search_reward": 0.0,
        "error": None,
    }
    if not valid or canonical is None:
        rec["elapsed_seconds"] = time.perf_counter() - t0
        return rec

    try:
        qed = float(_WORKER_GET_QED(mol))
        sa_des = float(_WORKER_GET_SA(mol))
        sa_raw = 10.0 - 9.0 * sa_des
        rec["qed"] = qed
        rec["sa_desirability"] = sa_des
        rec["sa_raw"] = sa_raw

        # Run single-molecule docking synchronously inside this worker process (no nested spawn)
        ligand_mol = os.path.join(_WORKER_PREDICTOR.temp_dir, "lig.mol")
        ligand_pdbqt = os.path.join(_WORKER_PREDICTOR.temp_dir, "lig.pdbqt")
        dock_pdbqt = os.path.join(_WORKER_PREDICTOR.temp_dir, "dock.pdbqt")
        for fp in (ligand_mol, ligand_pdbqt, dock_pdbqt):
            if os.path.exists(fp):
                os.remove(fp)

        _WORKER_PREDICTOR.gen_3d(canonical, ligand_mol)
        aff_list = _WORKER_PREDICTOR.docking(
            _WORKER_PREDICTOR.receptor_file, ligand_mol, ligand_pdbqt, dock_pdbqt
        )
        if not aff_list:
            raise ValueError("Empty QVina affinity list")
        affinity = float(aff_list[0])
        if not math.isfinite(affinity) or affinity >= 0.0:
            raise ValueError(f"Non-negative or non-finite docking affinity: {affinity}")

        rec["docking_affinity"] = affinity
        rec["activity"] = -affinity
        rec["search_reward"] = compute_geam_mood_reward(affinity, qed, sa_des)
        rec["status"] = "ok"
    except Exception as exc:
        rec["status"] = "docking_failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"

    rec["elapsed_seconds"] = time.perf_counter() - t0
    return rec


class ParallelQVinaScorer:
    """Persistent process pool for fast parallel QVina02 docking with exact deduplication cache."""

    def __init__(self, target: str, workers: int = 32, docking_cpu: int = 1, docking_seed: int = 42) -> None:
        self.target = target
        self.workers = max(1, workers)
        self.docking_cpu = docking_cpu
        self.docking_seed = docking_seed
        self.cache: dict[str, dict[str, Any]] = {}
        self.docking_calls = 0
        self.docking_successes = 0
        self._pool = mp.get_context("spawn").Pool(
            processes=self.workers,
            initializer=_worker_init,
            initargs=(target, docking_cpu, docking_seed),
        )

    def score_batch(self, smiles_list: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(smiles_list)
        to_dock_smis: list[str] = []
        to_dock_keys: list[str] = []
        pending_map: dict[str, list[int]] = {}

        for i, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi) if smi else None
            valid = mol is not None and mol.GetNumAtoms() > 0 and all(a.GetAtomicNum() > 0 for a in mol.GetAtoms())
            if not valid:
                results[i] = {
                    "smiles": None,
                    "input_smiles": smi,
                    "status": "invalid",
                    "activity": None,
                    "docking_affinity": None,
                    "qed": None,
                    "sa_raw": None,
                    "sa_desirability": None,
                    "search_reward": 0.0,
                    "error": "invalid_smiles",
                }
                continue
            canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if canon in self.cache:
                results[i] = dict(self.cache[canon])
                results[i]["cache_hit"] = True
            elif canon in pending_map:
                pending_map[canon].append(i)
            else:
                pending_map[canon] = [i]
                to_dock_smis.append(canon)
                to_dock_keys.append(canon)

        if to_dock_smis:
            docked = self._pool.map(_score_one, to_dock_smis)
            for canon, rec in zip(to_dock_keys, docked):
                self.docking_calls += 1
                if rec.get("status") == "ok":
                    self.docking_successes += 1
                self.cache[canon] = rec
                for idx in pending_map[canon]:
                    out = dict(rec)
                    out["cache_hit"] = False
                    results[idx] = out

        return [r for r in results if r is not None]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None


def run_daemon(target: str, workers: int, docking_cpu: int, docking_seed: int) -> None:
    """Line-delimited JSON scoring daemon over stdin/stdout for external envs like REINVENT4."""
    scorer = ParallelQVinaScorer(target=target, workers=workers, docking_cpu=docking_cpu, docking_seed=docking_seed)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            op = req.get("op")
            if op == "close":
                sys.stdout.write(
                    json.dumps(
                        {
                            "ok": True,
                            "docking_calls": scorer.docking_calls,
                            "docking_successes": scorer.docking_successes,
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
                break
            elif op == "score":
                recs = scorer.score_batch(list(req.get("smiles", [])))
                sys.stdout.write(
                    json.dumps(
                        {
                            "records": recs,
                            "docking_calls": scorer.docking_calls,
                            "docking_successes": scorer.docking_successes,
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
            else:
                sys.stdout.write(json.dumps({"error": f"Unknown op: {op}"}) + "\n")
                sys.stdout.flush()
    finally:
        scorer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel QVina02 scoring daemon.")
    parser.add_argument("--target", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--docking-cpu", type=int, default=1)
    parser.add_argument("--docking-seed", type=int, default=42)
    args = parser.parse_args()
    run_daemon(args.target, args.workers, args.docking_cpu, args.docking_seed)


if __name__ == "__main__":
    main()
