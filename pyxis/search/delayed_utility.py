"""Part I-1: Delayed QED/SA Penalty Evaluator for StereoLinkGPT MCTS.

Modulates QED (0.20) and SA (0.05) weights and feasibility penalties dynamically according to
MCTS fragment step (`cur_step`) and partial-prefix heavy atom count (`prefix_heavy_atoms`):
  - Early scaffold expansion (first 2-3 fragments / small core): suppresses QED/SA penalties so
    the core scaffold can stretch and occupy the 3D binding pocket freely.
  - Mature expansion / terminal states: applies the full Pareto-aligned multi-objective reward
    (0.75 docking + 0.20 QED + 0.05 SA) and feasibility/strict drug-likeness constraints.

Crucially, raw physical scores (DS, QED, SA_raw) in the SQLite cache remain untouched; this
evaluator computes depth-conditioned MCTS search rewards on the fly.
"""
from __future__ import annotations

import math
from typing import Any

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from pyxis.config import Part1Config, STRICT_QED_MIN, STRICT_SA_MAX


def _mol_from_smiles(smiles: str | None) -> Chem.Mol | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, OverflowError):
        return None


def _resolve_polar_props(smiles: str | None) -> tuple[float, float, int] | None:
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        props = Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol), rdMolDescriptors.CalcNumHBD(mol)
    except (ValueError, RuntimeError, OverflowError):
        return None
    return props if all(math.isfinite(x) for x in props) else None


def _resolve_mw(record: dict[str, Any]) -> float | None:
    """Use a finite recorded molecular weight, falling back to the molecule's SMILES."""
    mw = record.get("mw")
    if mw is not None:
        try:
            mw = float(mw)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if math.isfinite(mw):
                return mw

    mol = _mol_from_smiles(record.get("smiles"))
    if mol is None:
        return None
    try:
        mw = float(Descriptors.MolWt(mol))
    except (ValueError, RuntimeError, OverflowError):
        return None
    return mw if math.isfinite(mw) else None


def _resolve_heavy_atoms(record: dict[str, Any]) -> int | None:
    """Count atoms with atomic number greater than one in the recorded SMILES."""
    mol = _mol_from_smiles(record.get("smiles"))
    return mol.GetNumHeavyAtoms() if mol is not None else None


def count_prefix_heavy_atoms(prefix_smiles: str | None) -> int:
    """Count real heavy atoms (atomic num > 1) in a partial BRICS prefix SMILES."""
    if not prefix_smiles:
        return 0
    mol = Chem.MolFromSmiles(prefix_smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def compute_penalty_scale(
    cur_step: int,
    prefix_heavy_atoms: int | None,
    is_terminal: bool,
    cfg: Part1Config,
) -> float:
    """Return penalty/constraint weight scale lambda in [early_penalty_floor, 1.0]."""
    if not cfg.delayed_penalty_enabled or is_terminal:
        return 1.0

    # Fragment depth progress in [0, 1]
    if cur_step <= cfg.suppress_until_step:
        depth_alpha = 0.0
    elif cur_step >= cfg.full_penalty_from_step:
        depth_alpha = 1.0
    else:
        span = max(1, cfg.full_penalty_from_step - cfg.suppress_until_step)
        depth_alpha = (cur_step - cfg.suppress_until_step) / span

    # Heavy-atom progress in [0, 1] when prefix geometry is known
    if prefix_heavy_atoms is not None and prefix_heavy_atoms > 0:
        if prefix_heavy_atoms <= cfg.suppress_heavy_atoms:
            atom_alpha = 0.0
        elif prefix_heavy_atoms >= cfg.full_heavy_atoms:
            atom_alpha = 1.0
        else:
            span_a = max(1, cfg.full_heavy_atoms - cfg.suppress_heavy_atoms)
            atom_alpha = (prefix_heavy_atoms - cfg.suppress_heavy_atoms) / span_a
        # Use conservative min so neither small-atom nor shallow-step scaffolds get prematurely pruned.
        raw_alpha = min(depth_alpha, atom_alpha)
    else:
        raw_alpha = depth_alpha

    return float(cfg.early_penalty_floor + (1.0 - cfg.early_penalty_floor) * raw_alpha)


def legacy_v1_utility(record: dict[str, Any], cfg: Part1Config) -> float:
    """Exact StereoLinkGPT-v1 (activity_v7/utility.py) reward for apples-to-apples baseline arm."""
    if record.get("status") != "ok":
        return float(cfg.failed_reward)
    a = float(record["activity"])
    rq = float(record["qed"])
    rs = float(record["sa_raw"])
    if not all(math.isfinite(x) for x in (a, rq, rs)):
        return float(cfg.failed_reward)
    if rq > cfg.qed_threshold and rs < cfg.sa_threshold:
        return min(1.0, max(0.0, a / cfg.activity_scale))
    return -cfg.infeasible_offset - cfg.violation_weight * (
        max(0.0, (cfg.qed_threshold - rq) / cfg.qed_threshold)
        + max(0.0, (rs - cfg.sa_threshold) / (10.0 - cfg.sa_threshold))
    )


def delayed_mcts_utility(
    record: dict[str, Any],
    cfg: Part1Config,
    cur_step: int = 4,
    prefix_heavy_atoms: int | None = None,
    is_terminal: bool = False,
) -> float:
    """Compute depth-aware MCTS node utility.

    Supports:
    - `no_pareto_mode=True` (Part IV ablation): docking-only reward without QED/SA constraints.
    - `delayed_penalty_enabled=False`: exact legacy v1 utility.
    - `delayed_penalty_enabled=True`: delayed QED/SA penalty during early scaffold growth,
      ramping smoothly to the configured Pareto reward and penalties at maturity.
    """
    if record.get("status") != "ok":
        return float(cfg.failed_reward)

    a = float(record["activity"])
    rq = float(record["qed"])
    rs = float(record["sa_raw"])
    if not all(math.isfinite(x) for x in (a, rq, rs)):
        return float(cfg.failed_reward)

    dock_u = min(1.0, max(0.0, a / cfg.activity_scale))

    if cfg.no_pareto_mode:
        return dock_u

    if not cfg.delayed_penalty_enabled:
        return legacy_v1_utility(record, cfg)

    lam = compute_penalty_scale(cur_step, prefix_heavy_atoms, is_terminal, cfg)

    qed_u = min(1.0, max(0.0, rq))
    sa_u = min(1.0, max(0.0, (10.0 - rs) / 9.0))

    # Full Pareto-aligned composite utility.
    w_sum = cfg.weight_docking + cfg.weight_qed + cfg.weight_sa
    r_pareto = (cfg.weight_docking * dock_u + cfg.weight_qed * qed_u + cfg.weight_sa * sa_u) / max(w_sum, 1e-8)

    mw_pen = 0.0
    if cfg.mw_soft_cap is not None:
        mw = _resolve_mw(record)
        if mw is not None:
            mw_pen = min(cfg.mw_penalty_max, cfg.mw_penalty_slope * max(0.0, mw - cfg.mw_soft_cap))

    if rq > cfg.qed_threshold and rs < cfg.sa_threshold:
        strict_uplift = cfg.strict_bonus if (rq > STRICT_QED_MIN and rs < STRICT_SA_MAX) else 0.0
        strict_shortfall = 0.0
        if cfg.strict_shortfall_weight > 0:
            strict_shortfall = cfg.strict_shortfall_weight * (
                max(0.0, (STRICT_QED_MIN - rq) / STRICT_QED_MIN)
                + max(0.0, (rs - STRICT_SA_MAX) / (10.0 - STRICT_SA_MAX))
            )
        r_full = r_pareto + strict_uplift - strict_shortfall - mw_pen
        if cfg.le_bonus_weight > 0:
            ha = _resolve_heavy_atoms(record)
            if ha is not None:
                le = a / max(ha, 1)
                r_full += cfg.le_bonus_weight * min(1.0, max(0.0, (le - 0.32) / 0.15))
    else:
        violation_pen = cfg.infeasible_offset + cfg.violation_weight * (
            max(0.0, (cfg.qed_threshold - rq) / cfg.qed_threshold)
            + max(0.0, (rs - cfg.sa_threshold) / (10.0 - cfg.sa_threshold))
        )
        r_full = -(violation_pen + mw_pen)

    if cfg.polar_penalties_enabled:
        props = record["_polar_props"] if "_polar_props" in record else _resolve_polar_props(record.get("smiles"))
        if props is not None:
            clogp, tpsa, hbd = props
            polar_pen = 0.0
            if cfg.clogp_soft_cap is not None:
                polar_pen += min(cfg.clogp_penalty_max, cfg.clogp_penalty_slope * max(0.0, clogp - cfg.clogp_soft_cap))
            if cfg.tpsa_soft_floor is not None:
                polar_pen += min(cfg.tpsa_penalty_max, cfg.tpsa_penalty_slope * max(0.0, cfg.tpsa_soft_floor - tpsa))
            if cfg.hbd_min_target is not None:
                polar_pen += cfg.hbd_penalty_per_missing * max(0, cfg.hbd_min_target - hbd)
            r_full -= polar_pen

    r_early = dock_u

    return float((1.0 - lam) * r_early + lam * r_full)


class DelayedUtilityEvaluator:
    """Evaluate search records with a shared, optionally scheduled configuration."""

    def __init__(self, cfg: Part1Config | None = None):
        self.cfg = cfg if cfg is not None else Part1Config()

    def evaluate(self, record: dict[str, Any], cur_step: int = 4,
                 prefix_heavy_atoms: int | None = None, is_terminal: bool = False) -> float:
        return delayed_mcts_utility(record, self.cfg, cur_step, prefix_heavy_atoms, is_terminal)

    __call__ = evaluate
