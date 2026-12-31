"""Configuration and asset locations for Pyxis."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PYXIS_DATA_DIR", REPO_ROOT / "data")).expanduser()
RECEPTOR_DIR = Path(os.environ.get("PYXIS_RECEPTOR_DIR", REPO_ROOT / "receptors")).expanduser()
MODEL_DIR = Path(os.environ.get("PYXIS_MODEL_DIR", REPO_ROOT / "models")).expanduser()
MORL_ROOT = Path(os.environ.get("PYXIS_MORL_ROOT", REPO_ROOT)).expanduser()
QVINA = Path(os.environ.get("PYXIS_QVINA", MORL_ROOT / "bin" / "qvina02")).expanduser()

BENCHMARK5_TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
EXTRA10_TARGETS = ["esr1", "pparg", "brd4", "mdm2", "bace1", "hsd11b1", "hsp90a", "sert", "oprm1", "cb1"]
ALL_BENCHMARK_TARGETS: list[str] = [*BENCHMARK5_TARGETS, *EXTRA10_TARGETS]
EXTRA10_ACTIVE_MEDIANS = {
    "esr1": -7.0, "pparg": -8.8, "brd4": -8.4, "mdm2": -7.9, "bace1": -8.0,
    "hsd11b1": -9.2, "hsp90a": -7.9, "sert": -9.1, "oprm1": -8.8, "cb1": -8.8,
}
EXTRA10_TARGET_GEOMETRIES = {
    "esr1": ([-0.641, 52.441, 22.856], [20.35, 20.0, 21.539]),
    "pparg": ([17.388, 19.158, 14.672], [20.0, 20.0, 21.402]),
    "brd4": ([29.804, 16.245, -2.029], [20.0, 20.0, 20.0]),
    "mdm2": ([43.708, 12.329, 31.502], [20.0, 20.0, 22.402]),
    "bace1": ([10.326, -17.643, 8.308], [20.0, 21.522, 20.0]),
    "hsd11b1": ([-8.99, 57.064, 13.147], [21.907, 20.0, 20.0]),
    "hsp90a": ([76.035, -26.188, 62.217], [20.0, 20.0, 20.0]),
    "sert": ([33.062, 182.505, 143.19], [22.205, 20.0, 20.0]),
    "oprm1": ([138.466, 125.545, 133.617], [20.0, 20.0, 20.0]),
    "cb1": ([42.133, 29.135, 319.975], [20.0, 20.0, 22.364]),
}
EXTRA10_RECEPTOR_DIR = Path(os.environ.get(
    "PYXIS_EXTRA10_RECEPTOR_DIR", RECEPTOR_DIR
))
SERVER_EXTRA10_LORA_ROOT = Path(os.environ.get(
    "PYXIS_EXTRA10_LORA_ROOT", MODEL_DIR / "extra10" / "hv384_pareto128"
))


def get_extra10_target_geometry(target: str, receptor_dir: Path | str | None = None) -> dict[str, Any]:
    if target not in EXTRA10_TARGET_GEOMETRIES:
        raise ValueError(f"Unknown Extra10 target: {target}")
    center, size = EXTRA10_TARGET_GEOMETRIES[target]
    base = EXTRA10_RECEPTOR_DIR if receptor_dir is None else Path(receptor_dir)
    return {
        "receptor_file": str((base / f"{target}.pdbqt").resolve()),
        "box_center": list(center),
        "box_size": list(size),
    }


TYK2_TARGETS = ["tyk2_6nzp", "tyk2_8s9a"]
TYK2_ACTIVE_MEDIANS = {"tyk2_6nzp": -9.2, "tyk2_8s9a": -9.1}
TYK2_RECEPTOR_DIR = RECEPTOR_DIR / "tyk2_jh2_allosteric"


def get_tyk2_target_geometry(target: str, receptor_dir: Path | str | None = None) -> dict[str, Any]:
    base = Path(receptor_dir) if receptor_dir is not None else Path(
        os.environ.get("PYXIS_TYK2_RECEPTOR_DIR", str(TYK2_RECEPTOR_DIR))
    )
    if target == "tyk2_6nzp":
        filename, center = "tyk2_allosteric.pdbqt", [14.162, -3.505, 28.728]
    elif target == "tyk2_8s9a":
        filename, center = "tyk2_jh2_8s9a_chainA_ph74.pdbqt", [8.679, -37.137, 26.030]
    else:
        raise ValueError(f"Unknown TYK2 target: {target}")
    return {"receptor_file": str((base / filename).resolve()), "box_center": center, "box_size": [20.0] * 3}


# Official MOOD / GEAM / PS1 active docking score medians (kcal/mol, more negative is better).
BENCHMARK5_ACTIVE_MEDIANS = {
    "parp1": -10.0,
    "fa7": -8.5,
    "5ht1b": -8.7845,
    "braf": -10.3,
    "jak2": -9.1,
}

# Standard & Strict drug-likeness thresholds (Section II).
STANDARD_QED_MIN = 0.5
STANDARD_SA_MAX = 5.0
STRICT_QED_MIN = 0.7
STRICT_SA_MAX = 3.0

# Preserve the original configuration names for callers.
SERVER_FRAGMENT_MORL = MORL_ROOT
SERVER_NATIVE_BASE = MODEL_DIR / "native_best.pt"
SERVER_NATIVE_BASE_SHA = "cfb8c2cc9b2c37aae80635f902eeeeb37a93b88ced27825236cebd3e66e8ef36"
SERVER_VOCAB = DATA_DIR / "VOCAB.json"
SERVER_VOCAB_SHA = "8ec9f0befcd3293de9daefaaa2b13406b31325fea785390396d81f73f0b857c4"
SERVER_NATIVE_MODEL_SRC = Path(__file__).resolve().parent / "model" / "stereolinkgpt.py"
SERVER_CHEMBL_TRAIN_DIR = DATA_DIR / "dataset" / "train"
SERVER_CHEMBL_MOTHERS = SERVER_CHEMBL_TRAIN_DIR / "mothers.jsonl.gz"

# Trained 512-group hv384_pareto128 LoRA training roots for the 5 benchmark targets (seeds 42/43/44).
SERVER_BENCHMARK5_LORA_ROOT = MODEL_DIR / "benchmark5" / "hv384_pareto128"
SERVER_BENCHMARK5_PS1_ROOT = DATA_DIR / "benchmark5" / "ps1"


@dataclass
class Part1Config:
    """Switchable configuration for Part I optimizations and baseline/ablation arms."""

    arm_name: str = "part1_optimized_v2"

    # --- Optimization I-1: Delayed QED/SA Penalty in MCTS ---
    delayed_penalty_enabled: bool = True
    # Suppress QED/SA penalties when fragment step <= suppress_until_step (or prefix heavy atoms < suppress_heavy_atoms)
    suppress_until_step: int = 2
    full_penalty_from_step: int = 4
    suppress_heavy_atoms: int = 14
    full_heavy_atoms: int = 22
    early_penalty_floor: float = 0.05
    # Full-stage Pareto-aligned weights (matches RL 0.75 docking, 0.20 QED, 0.05 SA)
    weight_docking: float = 0.75
    weight_qed: float = 0.20
    weight_sa: float = 0.05
    qed_threshold: float = 0.5
    sa_threshold: float = 5.0
    strict_bonus: float = 0.06  # Gentle reward uplift when QED>0.7 & SA<3 at mature/terminal stages
    infeasible_offset: float = 0.05
    violation_weight: float = 0.50
    activity_scale: float = 15.0
    failed_reward: float = -2.0

    # --- Optimization I-2: Target-Aware Prefix Initialization ---
    target_aware_prefix_enabled: bool = True
    # Modes: "raw_ds" (top-12 raw rigid DS, 8..22 HA) | "le_hybrid_6_6" (6 LE-ranked 9..15 HA TA + 6 own-RL)
    target_aware_prefix_mode: str = "raw_ds"
    dynamic_prefix_refresh_enabled: bool = True
    refresh_interval: int = 600
    # When refreshing dynamic prefixes, prefer molecules balancing affinity with strict drug-likeness
    refresh_strict_prefer: bool = True

    # --- Optimization I-3: ExtraTrees Surrogate Target Transformation ---
    # Modes: "mean" (v1 baseline), "quantile", "top5_classifier", "hybrid_quantile_top5"
    surrogate_mode: str = "hybrid_quantile_top5"
    surrogate_quantile: float = 0.10  # Optimistic lower quantile (more negative DS = higher potential)
    surrogate_top_pct: float = 5.0    # Binary classifier positive class threshold (top 5% most negative DS)
    surrogate_cls_boost_kcal: float = 1.8  # Max affinity bonus (kcal/mol) from P(Top-5%) in hybrid mode

    # --- Online MCTS search controls (also ready for Part IV ablations) ---
    use_lora: bool = True
    no_pareto_mode: bool = False
    epsilon: float = 0.25
    proposal_count: int = 4
    sibling_similarity_threshold: float = 0.8
    max_split_depth: int = 20
    tree_iterations: int = 2000
    c_schedule: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.4, 0.6])
    success_target: int = 3000
    docking_budget: int = 3800
    max_tree_runs: int = 1024

    # Optional compact-molecule reward and prefix preferences.
    mw_soft_cap: float | None = None
    mw_penalty_slope: float = 0.0
    mw_penalty_max: float = 0.35
    strict_shortfall_weight: float = 0.0
    compact_prefix_mw_max: float | None = None
    compact_prefix_max_ha: int | None = None
    rollout_selection_full_lambda: bool = False
    le_bonus_weight: float = 0.0
    prefix_diversity_tanimoto: float | None = None
    online_diversity_bonus: float = 0.0
    feasible_rollout_gating: bool = False
    gate_tier1_qed_min: float = STRICT_QED_MIN
    gate_tier1_sa_max: float = STRICT_SA_MAX
    gate_tier2_qed_min: float = STANDARD_QED_MIN
    gate_tier2_sa_max: float = STANDARD_SA_MAX
    dynamic_weight_schedule: str | None = None
    bos_cold_start_prefixes: bool = False
    docking_exhaustiveness: int = 1

    # Optional polar rollout gates, utility penalties and prefix preferences.
    gate_tier1_clogp_max: float | None = None
    gate_tier1_tpsa_min: float | None = None
    gate_tier1_hbd_min: int | None = None
    gate_tier2_clogp_max: float | None = None
    gate_tier2_tpsa_min: float | None = None
    gate_tier2_hbd_min: int | None = None
    clogp_soft_cap: float | None = None
    clogp_penalty_slope: float = 0.0
    clogp_penalty_max: float = 0.30
    tpsa_soft_floor: float | None = None
    tpsa_penalty_slope: float = 0.0
    tpsa_penalty_max: float = 0.25
    hbd_min_target: int | None = None
    hbd_penalty_per_missing: float = 0.0
    polar_prefix_clogp_max: float | None = None
    polar_prefix_tpsa_min: float | None = None
    polar_prefix_hbd_min: int | None = None

    @property
    def polar_gates_enabled(self) -> bool:
        return any(bound is not None for bound in (
            self.gate_tier1_clogp_max, self.gate_tier1_tpsa_min, self.gate_tier1_hbd_min,
            self.gate_tier2_clogp_max, self.gate_tier2_tpsa_min, self.gate_tier2_hbd_min,
        ))

    @property
    def polar_penalties_enabled(self) -> bool:
        return self.clogp_soft_cap is not None or self.tpsa_soft_floor is not None or self.hbd_min_target is not None


def make_tyk2_polar_config(
    success_target: int = 6000, clinical_mode: bool = False, surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    cfg = Part1Config(
        arm_name="tyk2_polar_clinical" if clinical_mode else "tyk2_polar_discovery",
        use_lora=False, feasible_rollout_gating=True, delayed_penalty_enabled=True,
        suppress_until_step=3, full_penalty_from_step=6,
        target_aware_prefix_enabled=True, target_aware_prefix_mode="polar_hinge_12",
        dynamic_prefix_refresh_enabled=True, refresh_interval=600, docking_exhaustiveness=4,
        surrogate_mode=surrogate_mode, surrogate_quantile=0.10, surrogate_top_pct=5.0,
        dynamic_weight_schedule="tyk2_polar_clinical" if clinical_mode else "tyk2_polar_progressive",
        success_target=success_target, docking_budget=int(success_target * 1.35),
        max_tree_runs=max(4096, success_target),
    )
    return apply_budget_dynamic_schedule(cfg, 0)


def _apply_tyk2_polar_schedule(cfg: Part1Config, completed: int) -> Part1Config:
    clinical = cfg.dynamic_weight_schedule == "tyk2_polar_clinical"
    cfg.strict_bonus = cfg.strict_shortfall_weight = 0.0
    cfg.compact_prefix_mw_max = None
    cfg.refresh_strict_prefer = False
    cfg.suppress_heavy_atoms = 16
    cfg.proposal_count = 24 if clinical else 20
    cfg.prefix_diversity_tanimoto = 0.50
    cfg.mw_penalty_max = 0.25
    if completed < 3000:
        tier1 = (0.38, 4.0, 3.4, 95.0, 2) if clinical else (0.40, 4.0, 3.8, 80.0, 2)
        tier2 = (0.30, 4.5, 3.9, 80.0, 2) if clinical else (0.30, 4.5, 4.2, 70.0, 1)
        cfg.qed_threshold, cfg.sa_threshold = 0.30, 4.8
        cfg.weight_docking, cfg.weight_qed, cfg.weight_sa = 0.68, 0.24, 0.08
        cfg.mw_soft_cap = 470.0 if clinical else 465.0
        cfg.mw_penalty_slope = 0.0030
        cfg.clogp_penalty_slope, cfg.clogp_penalty_max = (0.10, 0.35) if clinical else (0.08, 0.30)
        cfg.tpsa_penalty_slope = 0.006
        cfg.tpsa_penalty_max = 0.30 if clinical else 0.25
        cfg.hbd_penalty_per_missing = 0.10 if clinical else 0.08
        prefix = (3.5, 90.0, 2) if clinical else (3.8, 80.0, 2)
        cfg.le_bonus_weight = 0.08
        cfg.full_heavy_atoms, cfg.max_split_depth = 26, 11
        cfg.epsilon = 0.20 if clinical else 0.22
        cfg.c_schedule = [0.25, 0.5, 1.0, 1.5]
        cfg.sibling_similarity_threshold = 0.62
        cfg.online_diversity_bonus = 0.06
        cfg.surrogate_cls_boost_kcal = 1.0
        cfg.compact_prefix_max_ha = 22
    else:
        tier1 = (0.35, 4.2, 3.7, 88.0, 2) if clinical else (0.35, 4.2, 4.0, 75.0, 1)
        tier2 = (0.28, 4.8, 4.1, 75.0, 1) if clinical else (0.25, 4.8, 4.4, 68.0, 1)
        cfg.qed_threshold, cfg.sa_threshold = 0.28, 5.0
        cfg.weight_docking, cfg.weight_qed, cfg.weight_sa = 0.74, 0.19, 0.07
        cfg.mw_soft_cap = 490.0 if clinical else 495.0
        cfg.mw_penalty_slope = 0.0022
        cfg.clogp_penalty_slope, cfg.clogp_penalty_max = (0.08, 0.30) if clinical else (0.07, 0.28)
        cfg.tpsa_penalty_slope = 0.005
        cfg.tpsa_penalty_max = 0.25 if clinical else 0.22
        cfg.hbd_penalty_per_missing = 0.08 if clinical else 0.06
        prefix = (3.8, 85.0, 2) if clinical else (4.0, 75.0, 1)
        cfg.le_bonus_weight = 0.07
        cfg.full_heavy_atoms, cfg.max_split_depth = 28, 12
        cfg.epsilon = 0.24 if clinical else 0.25
        cfg.c_schedule = [0.3, 0.6, 1.1, 1.6]
        cfg.sibling_similarity_threshold = 0.60
        cfg.online_diversity_bonus = 0.07
        cfg.surrogate_cls_boost_kcal = 0.9
        cfg.compact_prefix_max_ha = 24

    cfg.gate_tier1_qed_min, cfg.gate_tier1_sa_max = tier1[:2]
    cfg.gate_tier2_qed_min, cfg.gate_tier2_sa_max = tier2[:2]
    cfg.gate_tier1_clogp_max, cfg.gate_tier1_tpsa_min, cfg.gate_tier1_hbd_min = tier1[2:]
    cfg.gate_tier2_clogp_max, cfg.gate_tier2_tpsa_min, cfg.gate_tier2_hbd_min = tier2[2:]
    cfg.clogp_soft_cap, cfg.tpsa_soft_floor, cfg.hbd_min_target = tier1[2:]
    cfg.polar_prefix_clogp_max, cfg.polar_prefix_tpsa_min, cfg.polar_prefix_hbd_min = prefix
    return cfg


def make_tyk2_active_discovery_config(
    success_target: int = 6000, explore_mode: bool = False, surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    cfg = Part1Config(
        arm_name="tyk2_active_explore" if explore_mode else "tyk2_active_discovery",
        delayed_penalty_enabled=True, suppress_until_step=3, full_penalty_from_step=6,
        feasible_rollout_gating=True, surrogate_mode=surrogate_mode, surrogate_quantile=0.10,
        surrogate_top_pct=5.0, target_aware_prefix_enabled=True, target_aware_prefix_mode="le_hybrid_6_6",
        dynamic_prefix_refresh_enabled=True, refresh_interval=600, use_lora=not explore_mode,
        dynamic_weight_schedule="tyk2_progressive_explore" if explore_mode else "tyk2_progressive",
        docking_exhaustiveness=4, success_target=success_target, docking_budget=int(success_target * 1.35),
        max_tree_runs=max(4096, success_target),
    )
    return apply_budget_dynamic_schedule(cfg, 0)


def _apply_tyk2_schedule(cfg: Part1Config, completed: int) -> Part1Config:
    explore = cfg.dynamic_weight_schedule == "tyk2_progressive_explore"
    # Both the utility and prefix ranker must stay neutral to benchmark strictness.
    cfg.strict_bonus = cfg.strict_shortfall_weight = 0.0
    cfg.compact_prefix_mw_max = None
    cfg.refresh_strict_prefer = False
    if completed < 3000:
        cfg.gate_tier1_qed_min, cfg.gate_tier1_sa_max = 0.45, 3.8
        cfg.gate_tier2_qed_min, cfg.gate_tier2_sa_max = 0.32, 4.8
        cfg.qed_threshold, cfg.sa_threshold = 0.35, 4.8
        cfg.weight_docking, cfg.weight_qed, cfg.weight_sa = 0.68, 0.24, 0.08
        cfg.mw_soft_cap, cfg.mw_penalty_slope, cfg.mw_penalty_max = 465.0, 0.0030, 0.30
        cfg.le_bonus_weight = 0.10
        cfg.suppress_heavy_atoms, cfg.full_heavy_atoms = 16, 26
        cfg.max_split_depth, cfg.proposal_count = 10, 14
        cfg.epsilon = 0.28 if explore else 0.20
        cfg.c_schedule = [0.3, 0.6, 1.0, 1.5] if explore else [0.2, 0.4, 0.8, 1.2]
        cfg.sibling_similarity_threshold = 0.60 if explore else 0.65
        cfg.online_diversity_bonus = 0.07 if explore else 0.05
        cfg.surrogate_cls_boost_kcal = 0.8 if explore else 1.2
        cfg.compact_prefix_max_ha, cfg.prefix_diversity_tanimoto = 22, 0.50
    elif completed < 6000:
        cfg.gate_tier1_qed_min, cfg.gate_tier1_sa_max = 0.35, 4.2
        cfg.gate_tier2_qed_min, cfg.gate_tier2_sa_max = 0.25, 5.0
        cfg.qed_threshold, cfg.sa_threshold = 0.28, 5.0
        cfg.weight_docking, cfg.weight_qed, cfg.weight_sa = 0.76, 0.17, 0.07
        cfg.mw_soft_cap, cfg.mw_penalty_slope, cfg.mw_penalty_max = 500.0, 0.0022, 0.28
        cfg.le_bonus_weight = 0.08
        cfg.suppress_heavy_atoms, cfg.full_heavy_atoms = 16, 28
        cfg.max_split_depth, cfg.proposal_count = 11, 16
        cfg.epsilon = 0.28 if explore else 0.22
        cfg.c_schedule = [0.3, 0.6, 1.0, 1.5] if explore else [0.25, 0.5, 1.0, 1.5]
        cfg.sibling_similarity_threshold = 0.58 if explore else 0.62
        cfg.online_diversity_bonus = 0.08 if explore else 0.07
        cfg.surrogate_cls_boost_kcal = 0.7 if explore else 1.0
        cfg.compact_prefix_max_ha, cfg.prefix_diversity_tanimoto = 24, 0.50
    else:
        cfg.gate_tier1_qed_min, cfg.gate_tier1_sa_max = 0.25, 4.8
        cfg.gate_tier2_qed_min, cfg.gate_tier2_sa_max = 0.15, 5.5
        cfg.qed_threshold, cfg.sa_threshold = 0.20, 5.5
        cfg.weight_docking, cfg.weight_qed, cfg.weight_sa = 0.82, 0.12, 0.06
        cfg.mw_soft_cap, cfg.mw_penalty_slope, cfg.mw_penalty_max = 540.0, 0.0015, 0.25
        cfg.le_bonus_weight = 0.05
        cfg.suppress_heavy_atoms, cfg.full_heavy_atoms = 18, 30
        cfg.max_split_depth, cfg.proposal_count = 12, 16
        cfg.epsilon = 0.30 if explore else 0.25
        cfg.c_schedule = [0.3, 0.6, 1.2, 1.8]
        cfg.sibling_similarity_threshold = 0.60
        cfg.online_diversity_bonus = 0.08
        cfg.surrogate_cls_boost_kcal = 0.6 if explore else 0.8
        cfg.compact_prefix_max_ha, cfg.prefix_diversity_tanimoto = 26, 0.48
    return cfg


def make_baseline_v1_config(success_target: int = 3000) -> Part1Config:
    """Exact StereoLinkGPT-v1 (KG1) search baseline for apples-to-apples head-to-head comparison."""
    return Part1Config(
        arm_name="baseline_v1",
        delayed_penalty_enabled=False,
        target_aware_prefix_enabled=False,
        dynamic_prefix_refresh_enabled=True,
        refresh_strict_prefer=False,
        surrogate_mode="mean",
        epsilon=0.25,
        success_target=success_target,
        docking_budget=int(success_target * 1.25),
    )


def make_part1_v2_config(
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Full Part I optimized StereoLinkGPT-v2 configuration."""
    return Part1Config(
        arm_name="part1_optimized_v2",
        delayed_penalty_enabled=True,
        target_aware_prefix_enabled=True,
        target_aware_prefix_mode="raw_ds",
        dynamic_prefix_refresh_enabled=True,
        refresh_strict_prefer=True,
        surrogate_mode=surrogate_mode,
        surrogate_quantile=0.10,
        surrogate_top_pct=5.0,
        epsilon=0.25,
        success_target=success_target,
        docking_budget=int(success_target * 1.25),
    )


def make_part1_v2_le_hybrid_config(
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Upgraded Part I-2 (LE-ranked compact <=15 HA Target-Aware 6 + Own-RL 6 hybrid) + I-1 + I-3."""
    return Part1Config(
        arm_name="part1_v2_le_hybrid",
        delayed_penalty_enabled=True,
        target_aware_prefix_enabled=True,
        target_aware_prefix_mode="le_hybrid_6_6",
        dynamic_prefix_refresh_enabled=True,
        refresh_strict_prefer=True,
        surrogate_mode=surrogate_mode,
        surrogate_quantile=0.10,
        surrogate_top_pct=5.0,
        epsilon=0.25,
        success_target=success_target,
        docking_budget=int(success_target * 1.25),
    )


def make_part1_v21_compact_mw_config(
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Favor compact, strict drug-like molecules as the search matures."""
    return Part1Config(
        arm_name="part1_v21_compact_mw",
        delayed_penalty_enabled=True,
        suppress_until_step=2,
        full_penalty_from_step=4,
        suppress_heavy_atoms=12,
        full_heavy_atoms=18,
        weight_docking=0.60,
        weight_qed=0.32,
        weight_sa=0.08,
        strict_bonus=0.22,
        strict_shortfall_weight=0.28,
        mw_soft_cap=370.0,
        mw_penalty_slope=0.0045,
        mw_penalty_max=0.35,
        target_aware_prefix_enabled=False,
        dynamic_prefix_refresh_enabled=True,
        refresh_strict_prefer=True,
        compact_prefix_mw_max=380.0,
        compact_prefix_max_ha=16,
        surrogate_mode=surrogate_mode,
        surrogate_quantile=0.10,
        surrogate_top_pct=5.0,
        proposal_count=6,
        epsilon=0.18,
        max_split_depth=8,
        success_target=success_target,
        docking_budget=int(success_target * 1.25),
    )


def make_part1_v22_pareto_compact_div_config(
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Rank completed rollouts by full Pareto utility and favor diverse compact molecules."""
    return Part1Config(
        arm_name="part1_v22_pareto_compact_div",
        delayed_penalty_enabled=True,
        suppress_until_step=2,
        full_penalty_from_step=4,
        suppress_heavy_atoms=12,
        full_heavy_atoms=18,
        weight_docking=0.56,
        weight_qed=0.34,
        weight_sa=0.10,
        strict_bonus=0.28,
        strict_shortfall_weight=0.32,
        le_bonus_weight=0.12,
        mw_soft_cap=350.0,
        mw_penalty_slope=0.0055,
        mw_penalty_max=0.40,
        rollout_selection_full_lambda=True,
        online_diversity_bonus=0.06,
        target_aware_prefix_enabled=False,
        dynamic_prefix_refresh_enabled=True,
        refresh_strict_prefer=True,
        compact_prefix_mw_max=355.0,
        compact_prefix_max_ha=14,
        prefix_diversity_tanimoto=0.55,
        surrogate_mode=surrogate_mode,
        surrogate_quantile=0.10,
        surrogate_top_pct=5.0,
        proposal_count=10,
        epsilon=0.15,
        max_split_depth=6,
        success_target=success_target,
        docking_budget=int(success_target * 1.25),
    )


def make_part1_v23_feasible_gated_config(
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Gate completed rollouts by exact QED/SA feasibility in the v2.1 compact-MW search."""
    cfg = make_part1_v21_compact_mw_config(success_target, surrogate_mode)
    cfg.arm_name = "part1_v23_feasible_gated"
    cfg.feasible_rollout_gating = True
    cfg.proposal_count = 12
    cfg.epsilon = 0.15
    cfg.online_diversity_bonus = 0.03
    return cfg


def make_part1_v24_dynamic_budget_config(
    success_target: int = 12000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Progressive dynamic QED/SA weight & multi-stage leaf-gate schedule for scaled 6k/9k/12k exploration."""
    cfg = make_part1_v23_feasible_gated_config(success_target, surrogate_mode)
    cfg.arm_name = "part1_v24_dynamic_budget"
    cfg.dynamic_weight_schedule = "progressive_12k"
    cfg.docking_budget = int(success_target * 1.30)
    cfg.max_tree_runs = max(2048, int(success_target // 4))
    return cfg


def apply_budget_dynamic_schedule(cfg: Part1Config, completed_successes: int) -> Part1Config:
    """Update QED/SA weights, leaf-gate thresholds, and MW controls dynamically by budget progress."""
    if cfg.dynamic_weight_schedule in ("tyk2_progressive", "tyk2_progressive_explore"):
        return _apply_tyk2_schedule(cfg, completed_successes)
    if cfg.dynamic_weight_schedule in ("tyk2_polar_progressive", "tyk2_polar_clinical"):
        return _apply_tyk2_polar_schedule(cfg, completed_successes)
    if cfg.dynamic_weight_schedule != "progressive_12k":
        return cfg
    if completed_successes < 3000:
        # Stage 1 (0-3k): Strict drug-like core (identical to Pyxis v23)
        updates = dict(
            weight_docking=0.60, weight_qed=0.32, weight_sa=0.08,
            strict_bonus=0.22, strict_shortfall_weight=0.28,
            gate_tier1_qed_min=0.70, gate_tier1_sa_max=3.0,
            gate_tier2_qed_min=0.50, gate_tier2_sa_max=5.0,
            mw_soft_cap=370.0, mw_penalty_slope=0.0045,
            compact_prefix_mw_max=380.0, compact_prefix_max_ha=16,
            epsilon=0.15, online_diversity_bonus=0.03, max_split_depth=8,
            refresh_strict_prefer=True,
        )
    elif completed_successes < 6000:
        # Stage 2 (3k-6k): Standard drug-like & clinical PARP1/5HT1B/JAK2 active sweet spot
        updates = dict(
            weight_docking=0.72, weight_qed=0.20, weight_sa=0.08,
            strict_bonus=0.12, strict_shortfall_weight=0.10,
            gate_tier1_qed_min=0.50, gate_tier1_sa_max=4.0,
            gate_tier2_qed_min=0.35, gate_tier2_sa_max=5.0,
            mw_soft_cap=450.0, mw_penalty_slope=0.0030,
            compact_prefix_mw_max=460.0, compact_prefix_max_ha=22,
            epsilon=0.18, online_diversity_bonus=0.05, max_split_depth=9,
            refresh_strict_prefer=False,
        )
    elif completed_successes < 9000:
        # Stage 3 (6k-9k): Broad affinity-dominant kinase/BRAF/JAK2 active space
        updates = dict(
            weight_docking=0.84, weight_qed=0.10, weight_sa=0.06,
            strict_bonus=0.05, strict_shortfall_weight=0.03,
            gate_tier1_qed_min=0.30, gate_tier1_sa_max=4.5,
            gate_tier2_qed_min=0.20, gate_tier2_sa_max=5.5,
            mw_soft_cap=520.0, mw_penalty_slope=0.0020,
            compact_prefix_mw_max=530.0, compact_prefix_max_ha=26,
            epsilon=0.22, online_diversity_bonus=0.06, max_split_depth=10,
            refresh_strict_prefer=False,
        )
    else:
        # Stage 4 (9k-12k): Wide-aperture real-active recovery (including FA7/large actives)
        updates = dict(
            weight_docking=0.90, weight_qed=0.05, weight_sa=0.05,
            strict_bonus=0.00, strict_shortfall_weight=0.00,
            gate_tier1_qed_min=0.15, gate_tier1_sa_max=5.0,
            gate_tier2_qed_min=0.05, gate_tier2_sa_max=6.0,
            mw_soft_cap=600.0, mw_penalty_slope=0.0010,
            compact_prefix_mw_max=None, compact_prefix_max_ha=None,
            epsilon=0.25, online_diversity_bonus=0.08, max_split_depth=11,
            refresh_strict_prefer=False,
        )
    for k, v in updates.items():
        setattr(cfg, k, v)
    return cfg


def make_part4_ablation_config(
    arm_name: str,
    success_target: int = 3000,
    surrogate_mode: str = "hybrid_quantile_top5",
) -> Part1Config:
    """Build a Part IV ablation from its corresponding v21 or v23 configuration."""
    if arm_name in ("ablation_v23_eq_wo_gate", "ablation_v23_eq_coupled"):
        cfg = make_part1_v23_feasible_gated_config(success_target, surrogate_mode)
        cfg.arm_name = arm_name
        cfg.feasible_rollout_gating = False
        if arm_name == "ablation_v23_eq_coupled":
            cfg.early_penalty_floor = 1.0
            cfg.rollout_selection_full_lambda = True
        return cfg

    if arm_name in ("ablation_v23_no_lora", "ablation_v23_no_lora_bos"):
        cfg = make_part1_v23_feasible_gated_config(success_target, surrogate_mode)
        cfg.arm_name = arm_name
        cfg.use_lora = False
        cfg.bos_cold_start_prefixes = arm_name == "ablation_v23_no_lora_bos"
        return cfg

    cfg = make_part1_v21_compact_mw_config(success_target, surrogate_mode)
    cfg.arm_name = arm_name
    if arm_name == "ablation_no_lora":
        cfg.use_lora = False
    elif arm_name == "ablation_no_pareto":
        cfg.no_pareto_mode = True
    elif arm_name == "ablation_static_prefix":
        cfg.dynamic_prefix_refresh_enabled = False
    elif arm_name == "ablation_no_epsilon":
        cfg.epsilon = 0.0
    else:
        raise ValueError(f"Unknown Part IV ablation arm: {arm_name}")
    return cfg
