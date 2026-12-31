"""Three core objectives. ADMET annotations never silently replace target activity."""
import copy
import math
import time

from .common import append_json, sha256
from pyxis.config import RECEPTOR_DIR, QVINA
from rdkit import Chem
from pyxis.docking.chem_utils import get_qed, get_sa
from pyxis.docking.docking_utils import DockingVina

class DockingBudgetExhausted(RuntimeError):
    """The expensive scoring budget has been consumed."""


class CoreScorer:
    def __init__(self, config, log_path=None, predictor=None, max_docking_calls=None):
        if max_docking_calls is not None and (not isinstance(max_docking_calls,int) or max_docking_calls < 1):
            raise ValueError('max_docking_calls must be a positive integer')
        self.max_docking_calls = max_docking_calls
        self.config = copy.deepcopy(config)
        self.log_path = log_path
        self.cache = {}
        self.stats = {"requests": 0, "cache_hits": 0, "docking_calls": 0, "docking_successes": 0, "valid_smiles_requests": 0, "invalid_smiles_requests": 0, "budget_blocked_requests": 0}
        self.predictor = predictor
        lo, hi = config["activity_bounds"]
        if not hi > lo:
            raise ValueError("activity_bounds must be increasing")
        weights = config["weights"]
        if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("Three nonnegative finite weights with positive sum are required")
        self.weights = [w / sum(weights) for w in weights]
        self.metadata = {"target": config["target"], "activity_bounds": [lo, hi],
                         "core_objectives": ["activity", "qed", "sa_desirability"],
                         "sa_definition": "(10 - raw_SA) / 9; larger is easier to synthesize",
                         "docking_seed": config.get("docking_seed", 42),
                         "docking_exhaustiveness": config.get("docking_exhaustiveness", 1)}
        receptor = RECEPTOR_DIR / (config["target"] + ".pdbqt")
        if predictor is None:
            if not receptor.exists():
                raise ValueError("Unknown target or missing receptor: " + str(receptor))
            self.metadata["receptor_sha256"] = sha256(receptor)
            self.metadata["qvina_sha256"] = sha256(QVINA)

    def _predictor(self):
        if self.predictor is None:
            self.predictor = DockingVina(self.config["target"])
            self.predictor.exhaustiveness = self.metadata["docking_exhaustiveness"]
            self.predictor.num_cpu_dock = self.config["docking_cpu"]
            self.predictor.seed = self.config.get("docking_seed", 42)
            self.predictor.timeout_gen3d = self.config["timeout_gen3d"]
            self.predictor.timeout_dock = self.config["timeout_dock"]
        return self.predictor

    def score(self, smiles):
        self.stats["requests"] += 1
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        valid = mol is not None and mol.GetNumAtoms() > 0 and all(a.GetAtomicNum() > 0 for a in mol.GetAtoms())
        self.stats["valid_smiles_requests" if valid else "invalid_smiles_requests"] += 1
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if valid else None
        key = canonical if valid else "INVALID:" + str(smiles)
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return copy.deepcopy(self.cache[key])
        started = time.perf_counter()
        record = {"smiles": canonical, "input_smiles": smiles, "status": "invalid",
                  "activity": None, "docking_affinity": None, "qed": None,
                  "sa_raw": None, "sa_desirability": None, "objectives": None,
                  "search_reward": -1.0, "error": None}
        if valid:
            record["qed"] = float(get_qed(mol))
            record["sa_desirability"] = float(get_sa(mol))
            record["sa_raw"] = 10.0 - 9.0 * record["sa_desirability"]
            if record["qed"] < self.config["qed_min"] or record["sa_raw"] > self.config["sa_raw_max"]:
                record["status"] = "filtered"
            else:
                if self.max_docking_calls is not None and self.stats["docking_calls"] >= self.max_docking_calls:
                    self.stats["budget_blocked_requests"] += 1
                    raise DockingBudgetExhausted("Docking budget exhausted")
                self.stats["docking_calls"] += 1
                try:
                    affinity = float(self._predictor().predict([canonical])[0])
                    if not math.isfinite(affinity) or affinity > 0:
                        raise ValueError("Docking returned a failure sentinel or non-finite value")
                    record["docking_affinity"] = affinity
                    record["activity"] = -affinity
                    lo, hi = self.config["activity_bounds"]
                    norm_activity = min(1.0, max(0.0, (-affinity - lo) / (hi - lo)))
                    record["objectives"] = [norm_activity, record["qed"], record["sa_desirability"]]
                    record["search_reward"] = sum(w * v for w, v in zip(self.weights, record["objectives"]))
                    record["status"] = "ok"
                    self.stats["docking_successes"] += 1
                except Exception as exc:
                    record["status"] = "docking_failed"
                    record["error"] = type(exc).__name__ + ": " + str(exc)
        record["elapsed_seconds"] = time.perf_counter() - started
        self.cache[key] = copy.deepcopy(record)
        if self.log_path:
            append_json(self.log_path, record)
        return record

    def records(self):
        return [copy.deepcopy(v) for v in self.cache.values()]
