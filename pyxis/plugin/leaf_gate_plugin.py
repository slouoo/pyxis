"""Pre-oracle leaf selection and post-oracle rewards for a single Benchmark5 target and seed."""
from __future__ import annotations

import math
import os
import random
import sys
from collections import deque
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from pyxis.config import (
    SERVER_FRAGMENT_MORL, STANDARD_QED_MIN, STANDARD_SA_MAX, STRICT_QED_MIN, STRICT_SA_MAX,
    make_part1_v22_pareto_compact_div_config, make_part1_v23_feasible_gated_config,
)
from pyxis.search.delayed_utility import _mol_from_smiles, delayed_mcts_utility

try:
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    _morgan = GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint
except (AttributeError, ImportError):
    from rdkit.Chem import AllChem
    _morgan = partial(AllChem.GetMorganFingerprintAsBitVect, radius=2, nBits=2048)


Mode = Literal["original", "coupled_penalty", "pyxis_plugin"]
MODES: tuple[Mode, ...] = ("original", "coupled_penalty", "pyxis_plugin")
TIERS = ("strict", "standard", "fallback")


@dataclass
class PluginConfig:
    mode: Mode = "pyxis_plugin"
    seed: int = 42
    epsilon: float = 0.15
    online_diversity_bonus: float | None = None
    min_fit_samples: int = 80
    refit_every: int = 120
    surrogate_n_estimators: int = 64
    surrogate_quantile: float = 0.10
    surrogate_top_pct: float = 5.0
    surrogate_cls_boost_kcal: float = 1.8
    suppress_until_step: int = 2
    full_penalty_from_step: int = 4
    suppress_heavy_atoms: int = 12
    full_heavy_atoms: int = 18
    runtime_dir: str | Path | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown leaf gate mode {self.mode!r}")
        if self.online_diversity_bonus is None:
            factory = (make_part1_v22_pareto_compact_div_config if self.mode == "coupled_penalty"
                       else make_part1_v23_feasible_gated_config)
            self.online_diversity_bonus = factory().online_diversity_bonus
        if min(self.min_fit_samples, self.refit_every, self.surrogate_n_estimators) < 1:
            raise ValueError("Fit intervals and tree counts must be positive")
        if not 0 <= self.epsilon <= 1 or not 0 <= self.surrogate_quantile <= 1:
            raise ValueError("epsilon and surrogate_quantile must be in [0, 1]")
        if not 0 < self.surrogate_top_pct <= 100:
            raise ValueError("surrogate_top_pct must be in (0, 100]")


@lru_cache(maxsize=16384)
def canonical_smiles(smiles: str | None) -> str | None:
    """Use the daemon's isomeric identity, excluding empty and dummy-atom molecules."""
    mol = _mol_from_smiles(smiles)
    if mol is None or not mol.GetNumAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=32768)
def _fp(canonical: str) -> DataStructs.ExplicitBitVect:
    return _morgan(Chem.MolFromSmiles(canonical))


def _load_module(name: str, paths: list[str]) -> Any:
    spec = PathFinder.find_spec(name, paths)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot find {name} in {paths}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=8)
def _sa_scorer(runtime: Path) -> Callable[[Chem.Mol], float]:
    paths = [str(runtime), str(runtime / "utils")]
    if (runtime / "utils" / "chem_utils.py").is_file():
        # chem_utils imports its bundled sascorer by name. Isolate it from the host's modules.
        previous = sys.modules.get("sascorer")
        sys.path[:0] = paths
        try:
            if PathFinder.find_spec("sascorer", paths) is not None:
                sys.modules["sascorer"] = _load_module("sascorer", paths)
            get_sa = _load_module("chem_utils", [paths[1]]).get_sa
            # Like the daemon, load the fragment table before accepting this runtime.
            get_sa(Chem.MolFromSmiles("C"))
        except (ImportError, OSError, EOFError):
            pass
        else:
            return lambda mol: 10.0 - 9.0 * float(get_sa(mol))
        finally:
            del sys.path[:2]
            if previous is None:
                sys.modules.pop("sascorer", None)
            else:
                sys.modules["sascorer"] = previous
    # Some host environments ship only the standalone Benchmark5 scorer and fragment table.
    if PathFinder.find_spec("sascorer", paths) is not None:
        bundled = _load_module("sascorer", paths).calculateScore
        try:
            bundled(Chem.MolFromSmiles("C"))  # Load its fragment table before accepting this source.
        except OSError:
            pass
        else:
            return bundled
    from pyxis.docking import sascorer
    return sascorer.calculateScore


@lru_cache(maxsize=32768)
def _descriptors(canonical: str, runtime: Path) -> dict[str, Any] | None:
    mol = Chem.MolFromSmiles(canonical)
    raw_sa = _sa_scorer(runtime)
    try:
        qed, sa, mw = float(QED.qed(mol)), float(raw_sa(mol)), float(Descriptors.MolWt(mol))
    except (ArithmeticError, ValueError, RuntimeError):
        return None
    if not all(map(math.isfinite, (qed, sa, mw))):
        return None
    if qed > STRICT_QED_MIN and sa < STRICT_SA_MAX:
        tier = "strict"
    elif qed > STANDARD_QED_MIN and sa < STANDARD_SA_MAX:
        tier = "standard"
    else:
        tier = "fallback"
    return dict(canonical_smiles=canonical, canonical=canonical, qed=qed, sa_raw=sa, sa_desirability=(10.0 - sa) / 9.0,
                mw=mw, heavy_atoms=mol.GetNumHeavyAtoms(), tier=tier)


def _runtime_path(runtime_dir: str | Path | None) -> Path:
    return Path(runtime_dir or os.environ.get("BENCHMARK5_RUNTIME") or SERVER_FRAGMENT_MORL / "runtime").resolve()


def compute_mol_descriptors(smiles: str, runtime_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Return a fresh descriptor dictionary backed by the canonical SMILES and runtime cache."""
    if not isinstance(smiles, str):
        return None
    canonical = canonical_smiles(smiles)
    row = _descriptors(canonical, _runtime_path(runtime_dir)) if canonical is not None else None
    return row.copy() if row is not None else None


def _matrix(fps: Sequence[DataStructs.ExplicitBitVect]) -> np.ndarray:
    features = np.empty((len(fps), 2048), dtype=np.float32)
    for fp, row in zip(fps, features):
        DataStructs.ConvertToNumpyArray(fp, row)
    return features


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class OnlineExtraTreesSurrogate:
    """Fit from scratch on the first successful real observation of each canonical molecule."""

    def __init__(self, cfg: PluginConfig | None = None, *, seed: int = 42,
                 min_fit_samples: int = 80, refit_every: int = 120, cls_boost_kcal: float = 1.8) -> None:
        self.cfg = cfg or PluginConfig(seed=seed, min_fit_samples=min_fit_samples, refit_every=refit_every,
                                       surrogate_cls_boost_kcal=cls_boost_kcal)
        self.history: dict[str, float] = {}
        self.fit_size = 0
        self.regressor: ExtraTreesRegressor | None = None
        self.classifier: ExtraTreesClassifier | None = None

    @property
    def is_fitted(self) -> bool:
        return self.regressor is not None

    def observe(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            if record.get("status") != "ok":
                continue
            ds = _finite(record.get("docking_affinity"))
            canonical = canonical_smiles(record.get("smiles"))
            if canonical is not None and ds is not None:
                self.history.setdefault(canonical, ds)

        n, cfg = len(self.history), self.cfg
        if n < cfg.min_fit_samples or (self.is_fitted and n - self.fit_size < cfg.refit_every):
            return
        x = _matrix([_fp(smi) for smi in self.history])
        y = np.fromiter(self.history.values(), dtype=np.float64)
        # Docking scores are discretized. Ties at the fifth percentile share a label.
        top5 = y <= np.percentile(y, cfg.surrogate_top_pct)
        params = dict(n_estimators=cfg.surrogate_n_estimators, max_features=0.5, random_state=cfg.seed, n_jobs=2)
        regressor = ExtraTreesRegressor(**params).fit(x, y)
        classifier = ExtraTreesClassifier(**params).fit(x, top5)
        self.regressor, self.classifier, self.fit_size = regressor, classifier, n

    def predict(self, smiles_list: Sequence[str]) -> list[dict[str, Any]]:
        """Preserve input order. Missing predictions have null scores, including before the first fit."""
        result = [dict(predicted_docking_affinity=None, predicted_mean_ds=None, predicted_p_top5=None,
                       is_fitted=self.is_fitted) for _ in smiles_list]
        if self.regressor is None or self.classifier is None:
            return result
        valid = [(i, s) for i, raw in enumerate(smiles_list) if (s := canonical_smiles(raw)) is not None]
        if not valid:
            return result
        x = _matrix([_fp(s) for _, s in valid])
        trees = np.stack([tree.predict(x, check_input=False) for tree in self.regressor.estimators_])
        if len(self.classifier.classes_) == 1:
            probs = np.full(len(valid), float(self.classifier.classes_[0]))
        else:
            # Fixed reduction order also makes prediction reproducible with n_jobs=2.
            probs = np.mean([t.predict_proba(x, check_input=False)[:, 1]
                             for t in self.classifier.estimators_], axis=0)
        mean = trees.mean(axis=0)
        ds = np.clip(np.quantile(trees, self.cfg.surrogate_quantile, axis=0)
                     - self.cfg.surrogate_cls_boost_kcal * probs, -30.0, 0.0)
        for j, (i, _) in enumerate(valid):
            result[i].update(predicted_docking_affinity=float(ds[j]), predicted_mean_ds=float(mean[j]),
                             predicted_p_top5=float(probs[j]))
        return result


class PyxisLeafGatePlugin:
    """Select a batch before docking, then observe the real records and compute host rewards."""

    def __init__(self, cfg: PluginConfig | None = None) -> None:
        self.cfg = cfg or PluginConfig()
        self.runtime = _runtime_path(self.cfg.runtime_dir)
        self.pyxis_cfg = make_part1_v23_feasible_gated_config()
        self.coupled_cfg = make_part1_v22_pareto_compact_div_config()
        self.reward_config = self.coupled_cfg if self.cfg.mode == "coupled_penalty" else self.pyxis_cfg
        self.reward_config.suppress_until_step = self.cfg.suppress_until_step
        self.reward_config.full_penalty_from_step = self.cfg.full_penalty_from_step
        self.reward_config.suppress_heavy_atoms = self.cfg.suppress_heavy_atoms
        self.reward_config.full_heavy_atoms = self.cfg.full_heavy_atoms
        if self.cfg.online_diversity_bonus is not None:
            self.reward_config.online_diversity_bonus = self.cfg.online_diversity_bonus
        self.surrogate = OnlineExtraTreesSurrogate(self.cfg)
        self._rng = random.Random(self.cfg.seed)
        self._recent_fps: deque[DataStructs.ExplicitBitVect] = deque(maxlen=256)
        self._totals = dict(total_batches=0, selected_strict=0, selected_standard=0,
                            selected_fallback=0, traps_intercepted=0)

    def observe(self, records: Iterable[dict[str, Any]]) -> None:
        self.surrogate.observe(records)

    def _leaf_score(self, row: dict[str, Any], ds: float | None, cur_step: int,
                    prefix_heavy_atoms: int | None) -> float:
        cfg = self.reward_config
        qed_u = min(1.0, max(0.0, row["qed"]))
        sa_u = min(1.0, max(0.0, row["sa_desirability"]))
        activity = -ds if ds is not None else cfg.activity_scale * (0.5 * qed_u + 0.5 * sa_u)
        dock_u = min(1.0, max(0.0, activity / cfg.activity_scale))
        if self.cfg.mode == "coupled_penalty" or row["tier"] == "fallback":
            rec = dict(row, status="ok", activity=activity, smiles=row["canonical"])
            score = delayed_mcts_utility(rec, cfg, cur_step, prefix_heavy_atoms, is_terminal=True)
        elif row["tier"] == "standard":
            score = 0.60 * dock_u + 0.32 * qed_u + 0.08 * sa_u
        else:
            score = dock_u
        if cfg.online_diversity_bonus:
            similarities = DataStructs.BulkTanimotoSimilarity(_fp(row["canonical"]), self._recent_fps)
            score += cfg.online_diversity_bonus * (1.0 - max(similarities, default=0.0))
        return score

    def _cascade(self, ranked: list[str], rows: dict[str, dict[str, Any]], k: int) -> list[str]:
        selected: list[str] = []
        for tier in TIERS:
            active = [s for s in ranked if rows[s]["tier"] == tier]
            slots = k - len(selected)
            if len(active) <= slots:
                selected.extend(active)
            else:
                if k == 1:
                    explore = int(self._rng.random() < self.cfg.epsilon)
                else:
                    explore = min(slots, round(self.cfg.epsilon * k))
                drawn = self._rng.sample(active, explore)
                drawn_set = set(drawn)
                best = [s for s in active if s not in drawn_set][:slots - explore]
                selected.extend(best + drawn)
            if len(selected) == k:
                break
        return selected

    def select_candidates(self, candidates: Iterable[str], k_select: int = 1, cur_step: int = 4,
                          prefix_heavy_atoms: int | None = None,
                          seen: Collection[str] | None = None) -> tuple[list[str], dict[str, Any]]:
        """Return canonical selections and count one trap per batch in which a fitted non-Strict DS
        is more negative than the fitted DS of at least one selected Strict candidate.
        """
        if k_select < 0:
            raise ValueError("k_select must be non-negative")
        blocked = {canonical_smiles(s) for s in seen if isinstance(s, str)} if seen is not None else set()
        rows = {}
        for raw in candidates:
            smi = canonical_smiles(raw) if isinstance(raw, str) else None
            if smi is None or smi in blocked:
                continue
            blocked.add(smi)
            row = _descriptors(smi, self.runtime)
            if row is not None:
                rows[smi] = row

        selected = list(rows)[:k_select]
        trap = 0
        if selected and self.cfg.mode != "original":
            predictions = self.surrogate.predict(list(rows))
            ds = {s: p["predicted_docking_affinity"] if p["is_fitted"] else None
                  for s, p in zip(rows, predictions, strict=True)}
            ranked = sorted(rows, key=lambda s: self._leaf_score(rows[s], ds[s], cur_step, prefix_heavy_atoms),
                            reverse=True)
            if self.cfg.mode == "coupled_penalty":
                selected = ranked[:k_select]
            else:
                selected = self._cascade(ranked, rows, k_select)
                best_other = min((v for s, v in ds.items() if rows[s]["tier"] != "strict" and v is not None),
                                 default=math.inf)
                trap = int(any(rows[s]["tier"] == "strict" and ds[s] is not None and best_other < ds[s]
                               for s in selected))
        tiers = [rows[s]["tier"] for s in selected]
        counts = {f"selected_{tier}": tiers.count(tier) for tier in TIERS}
        counts["traps_intercepted"] = trap
        self._recent_fps.extend(_fp(s) for s in selected)
        self._totals["total_batches"] += 1
        for key, n in counts.items():
            self._totals[key] += n
        return selected, dict(valid_candidates=len(rows), selected_tiers=tiers, **counts)

    def compute_reward(self, record: dict[str, Any], cur_step: int = 4, prefix_heavy_atoms: int | None = None,
                       is_terminal: bool = False) -> float:
        original = self.cfg.mode == "original"
        failed = 0.0 if original else self.reward_config.failed_reward
        if record.get("status") != "ok":
            return failed
        ds = _finite(record.get("docking_affinity"))
        activity = -ds if ds is not None else _finite(record.get("activity"))
        if activity is None:
            return failed
        qed, sa = _finite(record.get("qed")), _finite(record.get("sa_raw"))
        sa_des = _finite(record.get("sa_desirability"))
        if sa is None and sa_des is not None:
            sa = 10.0 - 9.0 * sa_des
        mw = _finite(record.get("mw"))
        if qed is None or sa is None:
            smi = canonical_smiles(record.get("smiles"))
            leaf = _descriptors(smi, self.runtime) if smi is not None else None
            if leaf is not None:
                qed = leaf["qed"] if qed is None else qed
                sa = leaf["sa_raw"] if sa is None else sa
                mw = leaf["mw"] if mw is None else mw
        if qed is None or sa is None:
            return failed
        if original:
            desirability = sa_des if sa_des is not None else (10.0 - sa) / 9.0
            return min(20.0, max(0.0, activity)) / 20.0 * qed * desirability
        rec = dict(record, activity=activity, qed=qed, sa_raw=sa, mw=mw)
        return delayed_mcts_utility(rec, self.reward_config, cur_step, prefix_heavy_atoms,
                                    is_terminal=is_terminal or self.cfg.mode == "coupled_penalty")

    def positive_fitness(self, record: dict[str, Any], cur_step: int = 4, prefix_heavy_atoms: int | None = None,
                         is_terminal: bool = False) -> float:
        reward = self.compute_reward(record, cur_step, prefix_heavy_atoms, is_terminal)
        # Keep the original host's positive product rewards on their native roulette scale.
        return max(1e-4, reward if self.cfg.mode == "original" else reward + 1.0)

    def get_telemetry(self) -> dict[str, int]:
        return self._totals.copy()
