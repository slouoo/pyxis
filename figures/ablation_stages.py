"""Shared, read-only study inputs and export checks for Fig. 3 and Fig. S2."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys

# Direct invocation of a Windows conda interpreter skips activation. Its BLAS
# libraries need the matching DLLs on the process search path.
_bin = Path(sys.prefix) / "Library" / "bin"
if os.name == "nt" and _bin.is_dir():
    os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import pandas as pd


PROJECTS = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
HISTORY = PROJECTS / "pyxis_agy_stage00_01_20261223"
FRESH = PROJECTS / "pyxis_agy_stage02_03_20261224/analysis/stage03_fresh_A_results"
EXTRA = os.environ.get("PYXIS_EXTRA_OUT_DIR", "")
TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
CONTROLS = ["A00", "A10", "A01", "A11"]
STRICT, DOCK, FEAS, SERIES = METRICS = [
    "strict_hit_rate_pct", "docking_pass_rate_pct",
    "strict_feasibility_rate_pct", "independent_butina_clusters",
]
REVISIT, RECOVERY1, RECOVERY2 = BRANCH = [
    "br_d2_revisit_rate_pct", "br_d1_recovery_rate_pct", "br_d2_recovery_rate_pct",
]


@dataclass
class Results:
    history: pd.DataFrame
    replicated: int
    fresh: pd.DataFrame
    contrast: pd.DataFrame
    branch: pd.DataFrame


def target_means(path, controls, seeds, fields):
    df = pd.read_csv(path)
    df = df.loc[df.arm.isin(controls)].set_index(["arm", "target", "seed"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([controls, TARGETS, seeds], names=df.index.names)
    if not df.index.sort_values().equals(expected.sort_values()) or not np.isfinite(df[fields]).all().all():
        raise ValueError(f"Incomplete target by seed data in {path.name}")
    if path.name == "runs.csv":
        if not df.docking_successes.eq(3000).all():
            raise ValueError("Unexpected fresh docking budget")
        print(f"Stage 03: {len(df)} runs, {df.docking_successes.sum():,} docking successes")
    return df[fields].groupby(level=["arm", "target"]).mean()


def load_results():
    old = target_means(HISTORY / "05_per_target_seed_metrics.csv",
                       ["A01", "A11"], range(42, 45), METRICS)
    pairs = pd.read_csv(HISTORY / "06_paired_A01_analysis.csv")
    delta = pairs.loc[pairs.level == "target"].set_index("target").loc[TARGETS]
    delta = delta[[m + "_mean_diff" for m in METRICS]].set_axis(METRICS, axis=1)
    np.testing.assert_allclose(delta, (old.loc["A11"] - old.loc["A01"]).loc[TARGETS], atol=1e-8)
    history = old.groupby(level="arm").mean()
    print("Stage 01 (42-44)\n" + history.round(4).to_string())

    runs = target_means(FRESH / "runs.csv", CONTROLS, range(45, 50), METRICS + BRANCH)
    fresh = runs.groupby(level="arm").mean().loc[CONTROLS]
    contrasts = pd.read_csv(FRESH / "contrasts.csv")
    contrast = contrasts.loc[contrasts.contrast == "A11_minus_A01"].set_index("metric")
    cols = [t + "_mean" for t in TARGETS]
    difference = (runs.loc["A11"] - runs.loc["A01"]).loc[TARGETS, METRICS]
    np.testing.assert_allclose(contrast.loc[METRICS, cols].T, difference, atol=1e-8)
    np.testing.assert_allclose(contrast.loc[METRICS, "grand_mean"], difference.mean(), atol=1e-8)
    branch = pd.read_csv(FRESH / "branch_recovery_summary.csv").set_index(
        ["arm", "target"], verify_integrity=True)
    branch = branch[[m + "_mean" for m in BRANCH]].set_axis(BRANCH, axis=1)
    np.testing.assert_allclose(branch.loc[runs.index], runs[BRANCH], atol=1e-8)
    np.testing.assert_allclose(branch.xs("overall", level="target").loc[CONTROLS],
                               fresh[BRANCH], atol=1e-8)
    replicated = ((delta[DOCK] > 0) & (delta[SERIES] < 0)
                  & (difference[DOCK] > 0) & (difference[SERIES] < 0)).sum()
    print("Fresh (45-49)\n" + fresh[METRICS].round(4).to_string())
    print(f"A11 - A01: strict {difference[STRICT].mean():+.3f} pp "
          f"(sign-flip p={contrast.loc[STRICT, 'sign_flip_p']:g}), "
          f"docking {difference[DOCK].mean():+.2f} pp, series {difference[SERIES].mean():+.1f}, "
          f"replicated on {replicated}/5 targets")
    for key in BRANCH:
        a, b = fresh.loc[["A01", "A11"], key]
        print(f"{key}: {a:.3f}% -> {b:.3f}% ({b/a:.1f}x)")
    return Results(history, replicated, fresh, contrast, branch)


def title_left(ax, renderer):
    return ax.yaxis.get_tightbbox(renderer).transformed(ax.figure.transFigure.inverted()).x0


def check_layout(fig, groups, out_dir, stem, unequal):
    """Check each grid of comparable axes, leaving twins and colour scales out."""
    fig.canvas.draw()
    for label, axes in groups.items():
        bounds = np.array([ax.get_position().bounds for ax in axes])
        np.testing.assert_allclose(np.ptp(bounds[:, [1, 3]], axis=0), 0, atol=1e-6)
        if label not in unequal:
            np.testing.assert_allclose(np.ptp(bounds[:, 2]), 0, atol=1e-6)

    # The additional publication QA module is optional outside the authoring environment.
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ModuleNotFoundError as exc:
        if exc.name != "audit_panel_alignment":
            raise
        return
    ids = {ax: f"{label}{i}" for label, axes in groups.items() for i, ax in enumerate(axes)}
    rows = {label: [ids[ax] for ax in axes] for label, axes in groups.items()}
    exemptions = [dict(panels=rows[label], checks=["panel-width"], reason=reason)
                  for label, reason in unequal.items()]
    require_matplotlib_panel_alignment(
        fig, axes=list(ids), panel_ids=ids, row_groups=list(rows.values()), column_groups=[],
        exemptions=exemptions, strict=True,
        json_out=out_dir / "qa_ablation" / (stem + ".alignment.json"))


def mirror_pair(out_dir, extra_out_dir, stem):
    if extra_out_dir and extra_out_dir.resolve() != out_dir.resolve():
        extra_out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            shutil.copy2(out_dir / (stem + suffix), extra_out_dir)
