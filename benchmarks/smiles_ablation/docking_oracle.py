"""Benchmark5 docking and canonical, ordered batch scoring."""

from __future__ import annotations
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from types import ModuleType
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, QED

BENCHMARK5_BOXES = {
    "parp1": ((26.413, 11.282, 27.238), (18.521, 17.479, 19.995)),
    "fa7": ((10.131, 41.879, 32.097), (20.673, 20.198, 21.362)),
    "5ht1b": ((-26.602, 5.277, 17.898), (22.5, 22.5, 22.5)),
    "braf": ((84.194, 6.949, -7.081), (22.032, 19.211, 14.106)),
    "jak2": ((114.758, 65.496, 11.345), (19.033, 17.929, 20.283)),
}
BENCHMARK5_ACTIVE_MEDIANS = {
    "parp1": -10.0,
    "fa7": -8.5,
    "5ht1b": -8.7845,
    "braf": -10.3,
    "jak2": -9.1,
}
WEIGHTS = [0.75, 0.20, 0.05]


def load_sa_scorer(meta_dir: Path | None) -> ModuleType:
    folder = Path(meta_dir).resolve() if meta_dir else None
    if not folder or not all(
        (folder / f).is_file() for f in ("sascorer.py", "fpscores.pkl.gz")
    ):
        folder = Path(RDConfig.RDContribDir) / "SA_Score"
    spec = importlib.util.spec_from_file_location("smiles_sa", folder / "sascorer.py")
    if not spec or not spec.loader:
        raise ImportError(str(folder))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.readFragmentScores(str(folder / "fpscores"))
    except FileNotFoundError:
        module.readFragmentScores(str(folder / "fpscores.pkl.gz"))
    return module


def canonical_valid_smiles(smiles: str | None) -> str | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if (
        not mol
        or not mol.GetNumAtoms()
        or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    ):
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _dock_one_worker(args: tuple[str, str, Path, Path]) -> float:
    os.environ["OMP_NUM_THREADS"] = "1"
    from openbabel import pybel

    smiles, target, binary, receptor = args
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    params.enforceChirality = True
    if (
        AllChem.EmbedMolecule(mol, params) < 0
        and AllChem.EmbedMolecule(
            mol, randomSeed=0xF00D, useRandomCoords=True, enforceChirality=True
        )
        < 0
    ):
        raise ValueError("Embedding failed")
    try:
        AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass
    shm = "/dev/shm"
    root = (
        shm
        if os.path.isdir(shm) and os.access(shm, os.W_OK | os.X_OK)
        else tempfile.gettempdir()
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        source, lig, out = [
            str(Path(tmp) / name) for name in ("lig.mol", "lig.pdbqt", "dock.pdbqt")
        ]
        Chem.MolToMolFile(mol, source)
        next(pybel.readfile("mol", source)).write("pdbqt", lig, overwrite=True)
        cmd = [str(binary), "--receptor", str(receptor), "--ligand", lig, "--out", out]
        for key, values in zip(("center", "size"), BENCHMARK5_BOXES[target]):
            for axis, value in zip("xyz", values):
                cmd.extend([f"--{key}_{axis}", str(value)])
        cmd.extend("--cpu 1 --num_modes 10 --exhaustiveness 1 --seed 42".split())
        proc = subprocess.Popen(
            cmd,
            cwd=tmp,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _, err = proc.communicate(timeout=45)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.communicate()
            raise TimeoutError("QVina exceeded 45 seconds") from None
        if proc.returncode:
            raise RuntimeError(err.decode(errors="replace")[-500:])
        scores = [
            float(line.split()[3])
            for line in Path(out).read_text().splitlines()
            if line.startswith("REMARK VINA RESULT:")
        ]
        return min(x for x in scores if math.isfinite(x) and x <= 0)


def _asset(root: Path, name: str) -> Path:
    if (root / name).is_file():
        return root / name
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {name} under {root}, found {len(matches)}"
        )
    return matches[0]


class BatchDockingOracle:
    def __init__(
        self,
        target: str,
        docking_dir: Path,
        meta_dir: Path | None,
        workers: int = 8,
        max_docking_calls: int | None = None,
        log_path: Path | None = None,
    ):
        if target not in BENCHMARK5_BOXES:
            raise ValueError(target)
        root = Path(docking_dir).resolve()
        self.target = target
        self.binary = _asset(root, "qvina02")
        self.receptor = _asset(root, f"{target}.pdbqt")
        self.sa = load_sa_scorer(meta_dir)
        self.max_docking_calls = max_docking_calls
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.touch()
        self.stats = dict(
            requests=0,
            cache_hits=0,
            docking_calls=0,
            docking_successes=0,
            valid_smiles_requests=0,
            invalid_smiles_requests=0,
        )
        self.cache: dict[str, dict] = {}
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )

    def score_batch(self, smiles_list: list[str | None]) -> list[dict]:
        rows = []
        pending = {}
        fresh = []
        for raw in smiles_list:
            s = canonical_valid_smiles(raw)
            self.stats["requests"] += 1
            self.stats["valid_smiles_requests" if s else "invalid_smiles_requests"] += 1
            if s and s in self.cache:
                self.stats["cache_hits"] += 1
                rows.append(self.cache[s])
                continue
            row = dict(
                smiles=s,
                input_smiles=raw,
                status="invalid",
                activity=None,
                docking_affinity=None,
                qed=None,
                sa_raw=None,
                sa_desirability=None,
                objectives=None,
                search_reward=-1.0,
                success_index=None,
                error=None,
            )
            rows.append(row)
            if not s:
                continue
            mol = Chem.MolFromSmiles(s)
            try:
                sa = float(self.sa.calculateScore(mol))
                row.update(
                    qed=float(QED.qed(mol)), sa_raw=sa, sa_desirability=(10 - sa) / 9
                )
            except (ValueError, RuntimeError, OverflowError) as exc:
                row["error"] = str(exc)
                continue
            if (
                self.max_docking_calls is not None
                and self.stats["docking_calls"] >= self.max_docking_calls
            ):
                row["status"] = "budget_exhausted"
                continue
            pending[s] = self.pool.submit(
                _dock_one_worker, (s, self.target, self.binary, self.receptor)
            )
            self.stats["docking_calls"] += 1
            self.cache[s] = row
            fresh.append(row)
        for row in fresh:
            try:
                ds = pending[row["smiles"]].result()
            except (ImportError, PermissionError):
                raise
            except Exception as exc:
                row.update(status="docking_failed", error=repr(exc))
                continue
            self.stats["docking_successes"] += 1
            obj = [min(1.0, max(0.0, -ds / 15)), row["qed"], row["sa_desirability"]]
            row.update(
                status="ok",
                activity=-ds,
                docking_affinity=ds,
                objectives=obj,
                search_reward=sum(w * x for w, x in zip(WEIGHTS, obj)),
                success_index=self.stats["docking_successes"],
            )
        if self.log_path and fresh:
            with self.log_path.open("a", encoding="utf8") as log:
                for row in fresh:
                    print(json.dumps(row, allow_nan=False), file=log)
        return [dict(row, input_smiles=raw) for row, raw in zip(rows, smiles_list)]

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def __enter__(self) -> BatchDockingOracle:
        return self

    def __exit__(self, *args) -> None:
        self.close()
