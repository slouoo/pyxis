"""Plot three-seed transfer, retrosynthesis and controlled SA gating for Fig. S4."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

# Direct invocation of a Windows conda python.exe skips DLL path activation.
# Put its own BLAS runtime first before either figure imports NumPy.
_conda_bin = Path(sys.prefix) / "Library" / "bin"
if sys.platform == "win32" and _conda_bin.is_dir():
    os.environ["PATH"] = str(_conda_bin) + os.pathsep + os.environ.get("PATH", "")

if __package__:
    from figures._helpers.fig5_retro_base import DPI, set_style
else:
    from _helpers.fig5_retro_base import DPI, set_style
if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.stats import fisher_exact

BASE = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
DEFAULT_DATA_DIR = BASE / "plugin_validation_3seed_20261210"
GOODHART_DIR = BASE / "goodhart_causal_20261212"
STAGE02_DIR = (BASE / "pyxis_agy_stage02_03_20261224" /
               "analysis" / "stage02_B_pilot_results")
PAPER_DIR = Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures"))
DEFAULT_OUT_DIR = Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures"))
DEFAULT_PALETTE = "S1_B1_coral_cobalt"
MAIN = "Fig6_pyxis_plug_and_play_dual_pillar"
SUPP = "FigS4_pyxis_plug_and_play_extended"
HOSTS = ("ChemTSv2", "RationaleRL", "Graph GA")
HOST_IDS = tuple(h.lower().replace(" ", "_") for h in HOSTS)
HOST_KEYS = ("PRIMARY", "TEAL", "WARN")
HOST_MARKERS = ("o", "^", "s")
GATES = ("B000", "B100")
STD, RANDOM, YIELD = "S_std_iso_pct", "q_random_H_iso_pct", "solvable_strict_yield_calls_pct"
ENDPOINTS = (STD, RANDOM, YIELD)
MODES = ("original", "coupled_penalty", "pyxis_plugin")
MODE_NAMES = ("Original", "+ Coupled Penalty", "+ Pyxis Plugin")
MODE_KEYS = ("SLATE_LIGHT", "WARN", "PRIMARY")
TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
TARGET_LABELS = [t.upper() for t in TARGETS]
REF = "pyxis_ref"
# Table S2: matched Seed-42 Pyxis Full docking reference.
REF_HIT = 20.67
REF_TARGETS = (15.7, 3.3, 31.9, 21.2, 31.2)
PLAN_A_HIT = 17.96
PLAN_A_TARGETS = (13.80, 3.69, 32.90, 12.27, 27.14)


def arm(host, mode):
    return host.lower().replace(" ", "_") + "_" + mode


ARMS = [REF] + [arm(h, m) for h in HOSTS for m in MODES]
PLUGINS = [arm(h, MODES[-1]) for h in HOSTS]
SHORT_LABELS = ["Pyxis (Full)"] + [
    f"{host}  {label}" for host in HOSTS for label in ("Orig.", "Coupled", "+Plugin")
]


GG_ORIG, GG_COUPLED, GG_PLUGIN = ARMS[-3:]
AUDIT_ARMS = [REF, *PLUGINS[:2], GG_ORIG, GG_COUPLED, GG_PLUGIN]
AUDIT_LABELS = ["Pyxis (Full)", "ChemTSv2 +P", "RationaleRL +P",
                "Graph GA Orig.", "Graph GA Coupled", "Graph GA +P"]
WINDOWS = ["0–0.6k", "0.6–1.2k", "1.2–1.8k", "1.8–2.4k", "2.4–3.0k"]


def report(panel, frame):
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Incomplete values in {panel}")
    print(panel, frame.to_string(float_format=lambda x: f"{x:.1f}"), sep="\n")


def stage02_effects(directory):
    """Check the complete paired design before averaging seeds within each target."""
    keys = ["host", "arm", "target", "seed"]
    design = pd.MultiIndex.from_product([HOST_IDS, GATES, TARGETS, [45, 46, 47]], names=keys)
    runs = pd.read_csv(directory / "runs.csv").set_index(keys, verify_integrity=True)
    if len(runs) != len(design) or not runs.index.isin(design).all():
        raise ValueError("Expected a complete 3 × 2 × 5 × 3 Stage 02 pilot.")
    if not (runs.status.eq("completed") & runs.docking_calls.eq(3000) &
            runs.S_supported_iso.eq(True) & runs.n_route_missing.eq(0) &
            runs.n_route_crashes.eq(0)).all():
        raise ValueError("Stage 02 budget, completion, route or common-support check failed.")
    values = runs.loc[design, list(ENDPOINTS)]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Missing Stage 02 endpoints.")
    per_target = values.groupby(level=keys[:3], sort=False).mean()
    means = per_target.groupby(level=keys[:2], sort=False).mean()
    effects = pd.read_csv(directory / "contrasts.csv").set_index(["metric", "host"], verify_integrity=True)
    effects = effects.loc[pd.MultiIndex.from_product([ENDPOINTS, HOST_IDS], names=effects.index.names)].copy()
    if not (effects.n_supported_pairs.eq(15) & effects.n_supported_targets.eq(5)).all():
        raise ValueError("Expected all 15 target–seed pairs for each contrast.")
    delta = per_target.xs("B100", level="arm") - per_target.xs("B000", level="arm")
    for (metric, host), row in effects.iterrows():
        np.testing.assert_allclose(delta.loc[host, metric].mean(), row.mean_diff, atol=1e-10)
        if not row.ci95_boot_low <= row.mean_diff <= row.ci95_boot_high:
            raise ValueError(f"Invalid bootstrap interval for {host}, {metric}")
    effects["star"] = (effects.ci95_boot_low > 0) | (effects.ci95_boot_high < 0)
    print(f"Stage 02 | {len(runs)} runs, {runs.docking_calls.sum():,} calls, 15/15 pairs per host")
    print(means.to_string(float_format=lambda x: f"{x:.6f}"))
    report("B100 − B000 (pp) | * 95% bootstrap CI excludes zero",
           effects[["mean_diff", "ci95_boot_low", "ci95_boot_high"]])
    print("Graph GA | Random-H decreases on", int((delta.loc["graph_ga", RANDOM] < 0).sum()), "of 5 targets")
    return means, effects


def effect_label(row, unit=""):
    return f"{row.mean_diff:+.1f}{unit}{'*' if row.star else ''}".replace("-", "−")


def aligned_heading(ax, label, pad, p):
    # Resolve the left edge afresh with each output renderer (PDF and 600 dpi Agg).
    ax.annotate(label, xy=(0, 1), xycoords=(ax.yaxis.get_tightbbox, ax.transAxes),
                xytext=(0, pad), textcoords="offset points", ha="left", va="bottom",
                annotation_clip=False, color=p["INK"], fontsize=8.0, weight="bold",
                gid="panel-heading")


def read_pools(directory):
    keys = ["arm", "target", "seed"]
    pools = pd.read_csv(directory / "random_strict_per_pool.csv")
    index = pd.MultiIndex.from_product([AUDIT_ARMS, TARGETS, [42, 43, 44]], names=keys)
    pools = pools.set_index(keys, verify_integrity=True).loc[index].reset_index()
    np.testing.assert_allclose(pools.net_solvable_strict_pct,
                               pools.strict_hit_pct * pools.solved_pct / 100)
    return pools


def load_data(directory, summary_json=None):
    if summary_json is None:
        names = ("plugin_validation_summary_135runs.json", "plugin_validation_summary.json",
                 "plugin_validation_summary_45runs.json")
        summary_json = next((directory / n for n in names if (directory / n).is_file()), None)
        if summary_json is None:
            raise FileNotFoundError(f"No plug-in validation summary in {directory}")
    path = Path(summary_json)
    if not path.is_file() and not path.is_absolute():
        path = directory / path
    runs = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["per_run"])
    seeds = sorted(runs.seed.unique())
    if not runs.docking_calls.eq(3000).all() or (len(seeds) == 1 and seeds != [42]):
        raise ValueError("Expected 3,000 calls and a matching Pyxis reference seed set.")
    for alias, canonical in (("strict_hit_pct", "strict_hit_ratio_pct"), ("top5_strict_ds", "ds_top5pct_strict_qual")):
        if alias not in runs:
            runs[alias] = runs[canonical]
    if {"host", "mode"} <= set(runs):
        runs["arm"] = [arm(h, m) for h, m in zip(runs.host, runs["mode"])]
    columns = ["strict_hit_pct", "top5_strict_ds", "strict_scaffolds"]
    keys = ["arm", "target", "seed"]
    index = pd.MultiIndex.from_product([ARMS[1:], TARGETS, seeds], names=keys)
    raw = runs.set_index(keys, verify_integrity=True)[columns].reindex(index)
    if raw.isna().any().any() or len(runs) != len(index):
        raise ValueError("Expected complete metrics for all 45 arm–target combinations in every seed.")
    docking = raw.groupby(level=["arm", "target"]).mean()
    seed_means = raw.groupby(level=["arm", "seed"]).mean()
    docking.attrs.update(n_seeds=len(seeds), seed_sd=seed_means.groupby(level="arm").std().to_dict())

    def read(name, keys):
        return pd.read_csv(directory / f"retrosynthesis_{name}.csv").set_index(keys, verify_integrity=True)

    cohort = read("summary_by_cohort", ["cohort", "arm"])
    targets = read("per_target", ["cohort", "arm", "target"])
    bins = read("sa_stratified", ["arm", "sa_bin"])
    return docking, cohort, targets, bins


def title(ax, label, x=-0.12, **kwargs):
    ax.set_title(label, loc="left", x=x, **kwargs)
    ax.tick_params(length=2.3, pad=2)


def legend(ax, **kwargs):
    return ax.legend(handlelength=1.1, handletextpad=0.4, columnspacing=0.9,
                     labelspacing=0.30, borderaxespad=0.1, **kwargs)


def top_bars(ax, means, p):
    x = np.arange(3)
    multi = means.attrs.get("n_seeds", 1) > 1
    upper = 72
    for i, (mode, key, label) in enumerate(zip(MODES, MODE_KEYS, MODE_NAMES)):
        y = [means.loc[arm(h, mode), "strict_hit_pct"] for h in HOSTS]
        errors = [means.attrs["seed_sd"]["strict_hit_pct"][arm(h, mode)] for h in HOSTS] if multi else None
        bars = ax.bar(x + (i-1)*0.235, y, 0.215, color=p[key], label=label,
                      yerr=errors, error_kw=dict(ecolor=p["INK"], elinewidth=.65, capsize=1.8, capthick=.65),
                      edgecolor=p["SLATE"] if i == 0 else "none", lw=0.55, zorder=3)
        for j, (host, bar, value) in enumerate(zip(HOSTS, bars, y)):
            center = bar.get_x() + bar.get_width() / 2
            label_y = value + (errors[j] if multi else 0) + 1.5
            ax.text(center, label_y, f"{value:.1f}", ha="center", fontsize=5.8)
            if mode == MODES[-1]:
                ratio = value / means.loc[arm(host, MODES[0]), "strict_hit_pct"]
                label_y += 5
                ax.text(center, label_y, f"{ratio:.2f}×", ha="center", fontsize=6.2,
                        weight="bold", color=p["PRIMARY_DARK"])
            upper = max(upper, label_y + 8)
    ax.set(ylim=(0, upper), xlim=(-0.52, 2.55), ylabel="Strict Hit (%)")
    ax.set_xticks(x, [f"{h}\n({kind})" for h, kind in zip(HOSTS, ("SMILES-MCTS", "Prefix-GNN", "Evolutionary"))])
    legend(ax, loc="upper left")


def binding(scaffolds, depth, means, p):
    rows = np.arange(len(HOSTS))[::-1]
    original = means.loc[[arm(h, MODES[0]) for h in HOSTS]]
    for mode, key, label, offset in zip(MODES[1:], MODE_KEYS[1:], MODE_NAMES[1:], (.16, -.16)):
        values = means.loc[[arm(h, mode) for h in HOSTS]]
        folds = values.strict_scaffolds.to_numpy() / original.strict_scaffolds.to_numpy()
        gains = original.top5_strict_ds.to_numpy() - values.top5_strict_ds.to_numpy()
        for ax, widths, fmt in ((scaffolds, folds, "{:.1f}×"), (depth, gains, "{:+.2f}")):
            bars = ax.barh(rows + offset, widths, height=.28, color=p[key], label=label)
            ax.bar_label(bars, labels=[fmt.format(v) for v in widths], padding=2, fontsize=5.5,
                         color=p["PRIMARY_DARK"] if key == "PRIMARY" else p["TEXT_SUB"],
                         weight="bold" if key == "PRIMARY" else "normal")

    scaffolds.axvline(1, ls="--", lw=.7, color=p["BORDER"], zorder=0)
    depth.axvline(0, lw=.7, color=p["BORDER"])
    scaffolds.set(ylim=(-.48, 2.48), xlim=(0, 9.2), xticks=[1, 3, 5, 7])
    scaffolds.set_yticks(rows, HOSTS)
    scaffolds.tick_params(axis="y", length=0, pad=3)
    depth.tick_params(axis="y", left=False, labelleft=False)
    depth.set(xlim=(0, 2.15), xticks=[0, .5, 1, 1.5, 2])
    scaffolds.set_xlabel("Strict scaffolds (× vs. Orig.)", fontsize=6)
    depth.set_xlabel("DS gain (−ΔDS, kcal/mol)", fontsize=6)
    legend(scaffolds, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=5.7)
    scaffolds.figure.align_xlabels([scaffolds, depth])


def strict_test(strict):
    counts = strict.loc[[REF, PLUGINS[-1]], ["n_solved", "n_mols"]].astype(int)
    table = np.column_stack([counts.n_solved, counts.n_mols - counts.n_solved])
    return fisher_exact(table, alternative="two-sided").pvalue


def quadrant(ax, means, strict, p):
    full_hit = PLAN_A_HIT if means.attrs.get("n_seeds", 1) > 1 else REF_HIT
    hits = np.array([full_hit, *means.loc[PLUGINS, "strict_hit_pct"]])
    solved = strict.loc[[REF, *PLUGINS], "solved_pct"].to_numpy()
    names = ["Pyxis (Full)", *(f"{h} +P" for h in HOSTS)]
    rows = np.arange(len(names))[::-1]
    keys = ("HERO", "PRIMARY", "TEAL", "WARN")
    ax.set_yticks(rows, names, fontsize=6)
    for row, hit, rate, key, tick in zip(rows, hits, solved, keys, ax.get_yticklabels()):
        color = p[key]
        tick.set_color(color)
        ax.add_patch(FancyArrowPatch((hit, row), (rate, row),
                     arrowstyle="-|>,head_length=3.6,head_width=2.1", mutation_scale=1,
                     lw=1.75, color=color, shrinkA=4.2, shrinkB=4.6, zorder=3))
        ax.plot(hit, row, "o", mfc="white", mec=color, mew=1.1, ms=5.2, zorder=4)
        ax.plot(rate, row, "o", color=color, mec="white", mew=.6, ms=5.6, zorder=5)
        for value, offset, align in zip(sorted((hit, rate)), (-4, 4), ("right", "left")):
            ax.annotate(f"{value:.1f}%", (value, row), xytext=(offset, 0),
                        textcoords="offset points", ha=align, va="center", fontsize=5.6,
                        color=p.get(key + "_DARK", p[key]), weight="bold" if key in ("HERO", "WARN") else "normal")

    ratio = solved[0] / solved[-1]
    mant, exp = f"{strict_test(strict):.1e}".split("e")
    ax.text(98, 3.45, rf"Pyxis {ratio:.2f}× vs. Graph GA +P ($P = {mant} \times 10^{{{int(exp)}}}$)",
            ha="right", va="center", color=p["HERO_DARK"], weight="bold", fontsize=5.5)
    ax.set(xlim=(-6, 102), ylim=(-.4, 3.75), xticks=range(0, 101, 20), xlabel="Rate (%)")
    handles = [Line2D([], [], ls="none", marker="o", mfc=face, mec=edge, mew=width,
                      ms=size, label=name) for face, edge, width, size, name in
               (("white", p["INK"], 1.1, 5.2, "Heuristic Strict Hit"),
                (p["INK"], "white", .6, 5.6, "AiZynthFinder Solved"))]
    legend(ax, handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=5.8)


def target_bars(ax, targets, p):
    x = np.arange(5)
    for i, (a, name, key) in enumerate(zip([REF]+PLUGINS, ["Pyxis (Full)"]+[h+" + Plugin" for h in HOSTS],
                                          ["HERO", "PRIMARY", "TEAL", "WARN"])):
        values = targets.loc[("strict_top500", a), "solved_pct"].loc[TARGETS]
        bars = ax.bar(x+(i-1.5)*.19, values, .18, color=p[key], label=name, zorder=3)
        for j, (bar, value) in enumerate(zip(bars, values)):
            if i == 0 or (i == 3 and (TARGETS[j] in ("5ht1b", "jak2") or value == values.min())):
                ax.text(bar.get_x()+bar.get_width()/2, value+1.4, f"{value:.0f}%",
                        ha="center", fontsize=5.0 if i == 3 else 5.5, color=p[key+"_DARK"], weight="bold")
    ax.set_xticks(x, TARGET_LABELS)
    ax.set(ylim=(0,128), yticks=range(0, 101, 20), ylabel="AiZynthFinder solved (%)")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    legend(ax, loc="upper center", ncol=2, fontsize=5.8)


def main_figure(means, cohort, targets, p):
    fig = plt.figure(figsize=np.array((180, 126))/25.4)
    grid = fig.add_gridspec(2, 2, left=.078, right=.983, top=.94, bottom=.095, wspace=.36, hspace=.50)
    a = fig.add_subplot(grid[0, 0])
    pair = grid[0, 1].subgridspec(1, 2, wspace=.14)
    scaffolds = fig.add_subplot(pair[0])
    depth = fig.add_subplot(pair[1], sharey=scaffolds)
    for ax in (scaffolds, depth):
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0, pos.width, pos.height - .035])
    c = fig.add_subplot(grid[1, 0])
    # Leave room at the left edge for the cohort names.
    c.set_position(c.get_position().translated(.022, 0))
    d = fig.add_subplot(grid[1, 1])
    for ax, label in (
        (a, "A  Cross-paradigm strict hit gain"),
        (scaffolds, "B  Binding depth & scaffold gains over Original"),
        (c, "C  Heuristic hit vs. real retrosynthesis"),
        (d, "D  Per-target real retrosynthesis (Strict Top-500)"),
    ):
        title(ax, label, x=-.045 / ax.get_position().width, pad=6 if ax is a else 20)
    for ax in (a, d):
        ax.grid(axis="y")
    top_bars(a, means, p)
    binding(scaffolds, depth, means, p)
    quadrant(c, means, cohort.loc["strict_top500"], p)
    target_bars(d, targets, p)
    return fig


def heatmap(ax, docking, ref, p):
    values = docking.strict_hit_pct.unstack().loc[ARMS[1:], TARGETS]
    report("S4a | Strict hit (%)", pd.concat([ref.to_frame().T.rename(index={"strict_hit_pct": REF}), values]))
    data = np.vstack([ref, values])
    cmap = LinearSegmentedColormap.from_list("strict_hit", p["HEATMAP_STOPS"])
    mesh = ax.pcolormesh(data, cmap=cmap, vmin=0, vmax=np.ceil(data.max()/10)*10,
                         edgecolors="white", linewidth=0.55)
    for (r, c), value in np.ndenumerate(data):
        ax.text(c+.5, r+.5, f"{value:.1f}", ha="center", va="center", fontsize=6.0,
                color="white" if mesh.norm(value)>.83 else p["INK"], weight="bold" if r==0 else "normal")
    for r in [1, 4, 7]:
        ax.axhline(r, lw=0.75, color=p["BORDER"])
    ax.set_xticks(np.arange(5)+.5, TARGET_LABELS)
    ax.set_yticks(np.arange(10)+.5, SHORT_LABELS)
    ax.get_yticklabels()[0].set(color=p["HERO"], weight="bold")
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def cohort_bars(ax, cohort, p):
    y = np.arange(len(ARMS))
    specs = [("std_top500", "solved_pct", "Standard", "SLATE_LIGHT"),
             ("strict_top500", "solved_pct", "Strict", "PRIMARY"),
             ("strict_top500", "pct_solved_le3_steps", "Strict ≤3 steps", "TEAL")]
    report("S4b | AiZynthFinder (%)", pd.DataFrame({
        label: cohort.loc[group].loc[ARMS, metric] for group, metric, label, _ in specs
    }))
    for i, (group, metric, label, key) in enumerate(specs):
        values = cohort.loc[group].loc[ARMS, metric]
        bars = ax.barh(y+(i-1)*.25, values, .22, color=p[key])
        for j, value in enumerate(values):
            ax.text(110 + i*20, y[j], f"{value:.1f}", ha="center", va="center",
                    color=p["INK"] if i == 0 else p[key], fontsize=5.7,
                    weight="bold" if j in (0, 9) else "normal")
        ax.text(110 + i*20, -.72, ("Std", "Strict", "≤3")[i], ha="center",
                color=p["INK"] if i == 0 else p[key], weight="bold", fontsize=5.6)
        bars[1].set_label(label)
    ax.set_yticks(y, SHORT_LABELS, fontsize=5.6)
    ax.get_yticklabels()[0].set(color=p["HERO"], weight="bold")
    ax.set(xlim=(0,160), ylim=(9.55,-.55), xticks=[0,25,50,75,100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("AiZynthFinder solved (%)", x=.32)
    legend(ax, loc="lower left", bbox_to_anchor=(0,1.065), ncol=3, fontsize=5.4)


def sa_bins(ax, bins, std, p):
    labels = ["Pyxis (Full)"]+[h+" +P" for h in HOSTS]
    arms = [REF]+PLUGINS
    total = std.loc[arms, "n_mols"]
    low, mid = [bins.xs(key, level="sa_bin").loc[arms] for key in ("SA < 2.5", "2.5 <= SA < 3.0")]
    shares = [100*low.n_mols/total, 100*mid.n_mols/total]
    shares.append(100-shares[0]-shares[1])
    report("S4c | Standard Top-500 (%)", pd.DataFrame({
        "N": total, "SA<2.5": shares[0], "2.5–3": shares[1], "SA≥3": shares[2],
        "n(2.5–3)": mid.n_mols, "Solved <2.5": low.solved_pct, "Solved 2.5–3": mid.solved_pct
    }))
    y = np.arange(4)
    left = np.zeros(4)
    for share, key, label in zip(shares, ("PRIMARY", "WARN", "SLATE_SOFT"),
                                  ("SA < 2.5", "2.5 ≤ SA < 3", "SA ≥ 3")):
        ax.barh(y, share, .46, left=left, color=p[key], label=label)
        left += share.to_numpy()
    for i, a in enumerate(arms):
        for x, frame in [(114, low), (141, mid)]:
            ax.text(x, i, f"{frame.loc[a, 'solved_pct']:.1f}", ha="center", va="center", fontsize=6.3)
    ax.text(127.5, -.95, "Solved in bin (%)", ha="center", weight="bold", fontsize=6.1)
    for x, key, label in [(114, "PRIMARY_DARK", "<2.5"), (141, "WARN_DARK", "2.5–3")]:
        ax.text(x, -.53, label, ha="center", fontsize=5.6, color=p[key])
    ax.set_yticks(y, labels, fontsize=5.8)
    ax.get_yticklabels()[0].set(color=p["HERO"], weight="bold")
    ax.set(xlim=(0,151), ylim=(3.6,-1.14))
    ax.set_xticks([0,50,100])
    ax.spines["bottom"].set_bounds(0,100)
    ax.set_xlabel("Share of Standard Top-500 (%)", x=.34)
    legend(ax, loc="lower left", bbox_to_anchor=(-.03,1.065), ncol=3, fontsize=5.6)
    a = arms[-1]
    n, denom = mid.loc[a, "n_mols"], total.loc[a]
    ax.text(shares[0].loc[a] + shares[1].loc[a]/2, 3,
            f"{int(n)}/{int(denom)}  ({100*n/denom:.1f}%)", ha="center", va="center",
            fontsize=6, color="white", weight="bold")


def drift(left, right, directory, p):
    data = pd.read_csv(directory / "trajectory_drift.csv")
    data = data.set_index(["arm", "target", "seed", "chunk"], verify_integrity=True)
    grouped = data.groupby(level=["arm", "chunk"])
    arms = [REF, *PLUGINS]
    # Average available pools only. Some windows have no strict hits.
    print("S4d | Pools per window", grouped.size().unstack().loc[arms].to_string(), sep="\n")
    for ax, column, heading, ymax in [
        (left, "boundary_pack_25_30_pct", "Boundary packing (%)\n2.5 ≤ SA < 3.0", 100),
        (right, "unprec_ring_pct", "Unprecedented rings (%)\nChEMBL37", 24)
    ]:
        rates = grouped[column].mean().unstack().loc[arms, range(5)]
        rates.columns = WINDOWS
        report("S4d | " + column, rates)
        for a, name, key, marker, ls in zip(arms, AUDIT_LABELS[:3]+[AUDIT_LABELS[-1]],
                                           ("HERO", "PRIMARY", "TEAL", "WARN"),
                                           ("o", "D", "^", "s"), ("-", "--", ":", "-")):
            values = rates.loc[a].to_numpy()
            ax.plot(range(5), values, color=p[key], marker=marker, ms=4,
                    mec="white", mew=.45, ls=ls, lw=1.45, label=name)
            if a in (REF, GG_PLUGIN):
                for j in (0, 4):
                    offset = -12 if ax is left and a == REF else 6
                    ax.annotate(f"{values[j]:.1f}", (j, values[j]), xytext=(0, offset),
                                textcoords="offset points", color=p[key+"_DARK"],
                                fontsize=5.6, ha="center", va="center", weight="bold")
        ax.set(xlim=(-.45, 4.45), ylim=(0, ymax))
        ax.set_xticks(range(5), WINDOWS, rotation=40, ha="right", rotation_mode="anchor")
        ax.tick_params(labelsize=5.6, length=2.3, pad=2)
        ax.set_yticks(range(0, ymax+1, 25 if ax is left else 5))
        ax.grid(axis="y")
        ax.set_title(heading, loc="center", fontsize=6.2, pad=5)
    legend(left, loc="lower center", bbox_to_anchor=(1.12, 1.15), ncol=4, fontsize=5.6)


def random_heatmap(ax, pools, p):
    rates = pools.groupby(["arm", "target"]).solved_pct.mean().unstack().loc[AUDIT_ARMS, TARGETS]
    report("S4e | Random Strict-300 solved (%)", rates)
    mesh = ax.pcolormesh(rates.to_numpy(), cmap=LinearSegmentedColormap.from_list(
        "random_solved", p["HEATMAP_STOPS"]), vmin=0, vmax=100, edgecolors="white", linewidth=.6)
    for (row, col), value in np.ndenumerate(rates.to_numpy()):
        ax.text(col+.5, row+.5, f"{value:.1f}", ha="center", va="center", fontsize=6.6,
                color="white" if mesh.norm(value) > .76 else p["INK"],
                weight="bold" if row == 0 else "normal")
    ax.set_xticks(np.arange(5)+.5, TARGET_LABELS)
    ax.set_yticks(np.arange(6)+.5, AUDIT_LABELS)
    ax.get_yticklabels()[0].set(color=p["HERO"], weight="bold")
    ax.invert_yaxis()
    ax.tick_params(length=0, labelsize=6)
    ax.spines[:].set_visible(False)


def stage02_forest(ax, effects, p):
    ax.axvline(0, ls=(0, (3, 2.4)), lw=.75, color=p["SLATE"], zorder=0)
    centers = [8, 4.5, 1]
    handles = []
    for host, name, key, marker, offset in zip(HOST_IDS, HOSTS, HOST_KEYS, HOST_MARKERS, (1, 0, -1)):
        color = p[key]
        handles.append(Line2D([], [], marker=marker, ls="none", ms=4, color=color, label=name))
        for metric, center in zip(ENDPOINTS, centers):
            row = effects.loc[(metric, host)]
            lo, mid, hi = row.ci95_boot_low, row.mean_diff, row.ci95_boot_high
            y = center + offset
            ax.errorbar(mid, y, xerr=[[mid-lo], [hi-mid]], fmt=marker, color=color,
                        ms=4.6, mec="white", mew=.55, elinewidth=1.1, capsize=2.1)
            # Keep labels clear of both the interval and the zero reference.
            right = mid < 0
            anchor = max(0, hi) if right else min(0, lo)
            ax.annotate(effect_label(row), (anchor, y),
                        xytext=(3 if right else -3, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=5.6,
                        color=p.get(key+"_DARK", color), weight="bold" if row.star else "normal")
    ax.set(xlim=(-17, 13.5), ylim=(-.8, 9.8), xticks=[-15, -10, -5, 0, 5, 10])
    ax.set_yticks(centers, ["SA-std. solved", "Random strict", "Pool yield"])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel("Difference (pp) with 95% bootstrap CI", fontsize=6.2)
    legend(ax, handles=handles, loc="lower center", bbox_to_anchor=(.47, 1.02),
           ncol=3, fontsize=5.5, borderpad=0)


def stage02_curves(g, h, directory, p):
    fine = pd.read_csv(directory / "fine_sa_bins.csv")
    drift = pd.read_csv(directory / "window_drift.csv")
    bins = ["<2.0", "[2.0,2.25)", "[2.25,2.5)", "[2.5,2.75)", "[2.75,3.0)"]
    labels = ["<2.0", "2.0–2.25", "2.25–2.5", "2.5–2.75", "2.75–3.0"]
    index = pd.MultiIndex.from_product([HOST_IDS, GATES], names=["host", "arm"])
    calibration = fine.loc[fine.delta_ds_bin == "all"].pivot(
        index=["host", "arm"], columns="sa_bin", values="solve_rate_pct").loc[index, bins]
    windows = drift.loc[drift.level == "host_arm"].pivot(
        index=["host", "arm"], columns="window_600", values="absent_ring_pct_H").loc[index, 1:5]
    for ax, frame, ticks, ylabel, ymax in [
            (g, calibration, labels, "Solved (%)", 105),
            (h, windows, WINDOWS, "Absent rings (%)", 30)]:
        report("Stage 02 | " + ylabel, frame)
        handles = []
        for gate, ls, filled in zip(GATES, ("--", "-"), (False, True)):
            handles.append(Line2D([], [], label="QED + SA gate" if filled else "QED gate", color=p["SLATE"], lw=1.15, ls=ls,
                                  marker="o", ms=3.8, mfc=p["SLATE"] if filled else "white"))
            offsets = (-.15, 0, .15) if ax is g else (.18, 0, -.18)
            for host, key, marker, shift in zip(HOST_IDS, HOST_KEYS, HOST_MARKERS, offsets):
                values = frame.loc[(host, gate)].to_numpy()
                color = p[key]
                # Dodge hosts within each category, keeping both gates at the same x.
                x = np.arange(5) + shift
                ax.plot(x, values, color=color, marker=marker, ls=ls, lw=1.2 if filled else 1.05,
                        ms=3.35 if filled else 4.1, mfc=color if filled else "white",
                        mec=color, mew=.55 if filled else .85)
                if ax is h and host == "graph_ga":
                    for j in (0, 4):
                        ax.annotate(f"{values[j]:.1f}", (x[j], values[j]),
                                    xytext=(-4 if j == 0 else 4, 3 if filled else -3),
                                    textcoords="offset points", ha="right" if j == 0 else "left",
                                    va="center", weight="bold", color=p["WARN_DARK"], fontsize=5.5)
        margin = .40 if ax is g else .88
        ax.set(xlim=(-margin, 4+margin), ylim=(0, ymax),
               yticks=range(0, ymax+1, 25 if ax is g else 5))
        ax.set_ylabel(ylabel, fontsize=6.8, labelpad=2.5)
        ax.set_xticks(range(5), ticks, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Synthetic accessibility (SA) bin" if ax is g else "Search window (molecules)", fontsize=6.2)
        legend(ax, handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.02),
               ncol=2, fontsize=5.6, borderpad=0)


def supplement(docking, cohort, bins, directory, p, stage02_dir=STAGE02_DIR):
    pools = read_pools(directory)
    if docking.attrs["n_seeds"] != 3:
        raise ValueError("Fig. S4 requires the three-seed validation data.")
    shared = pools.groupby(["arm", "target"]).strict_hit_pct.mean()
    keys = shared.index.intersection(docking.index)
    np.testing.assert_allclose(shared.loc[keys], docking.loc[keys, "strict_hit_pct"])
    means = docking.groupby(level="arm").mean()
    means.attrs.update(docking.attrs)
    ref = pools[pools.arm == REF].groupby("target").strict_hit_pct.mean().loc[TARGETS]
    fig = plt.figure(figsize=np.array((180, 244))/25.4)
    a = fig.add_axes([.162, .768, .815, .194])
    b = fig.add_axes([.162, .526, .305, .172])
    c = fig.add_axes([.624, .526, .353, .172])
    scaffolds = fig.add_axes([.162, .292, .165, .156])
    depth = fig.add_axes([.347, .292, .165, .156], sharey=scaffolds)
    e = fig.add_axes([.660, .292, .317, .156])
    bottom = fig.add_gridspec(1, 3, left=.112, right=.977, bottom=.068, top=.210, wspace=.27)
    f, g, h = [fig.add_subplot(cell) for cell in bottom]
    heatmap(a, docking, ref, p)
    cohort_bars(b, cohort, p)
    sa_bins(c, bins, cohort.loc["std_top500"], p)
    binding(scaffolds, depth, means, p)
    scaffolds.set_xlim(0, 10.2)
    depth.set_xlim(0, 2.25)
    random_heatmap(e, pools, p)
    _, effects = stage02_effects(stage02_dir)
    stage02_forest(f, effects, p)
    stage02_curves(g, h, stage02_dir, p)
    for ax in (f, g, h):
        ax.tick_params(labelsize=5.7)
        ax.tick_params(axis="x", length=2.3, pad=2)
    for ax in fig.axes:
        ax.grid(False, which="both")
    for ax, pad, label in [
        (a, 9, "a  Per-target strict hit (%) across generative frameworks"),
        (b, 23, "b  Standard, strict and ≤3-step solvability"),
        (c, 23, "c  SA boundary packing in the Standard Top-500"),
        (scaffolds, 18, "d  Scaffold & docking-score gains over Original"),
        (e, 18, "e  Unbiased Random Strict-300 solvability by target (%)"),
        (f, 15, "f  SA-gating contrast (QED+SA − QED)"),
        (g, 15, "g  Fine-grained SA calibration"),
        (h, 15, "h  Ring-novelty drift over search"),
    ]:
        aligned_heading(ax, label, pad, p)
    return fig


def publish_copy(source, target):
    # Stage directly in the destination to inherit its permissions instead
    # of a private temporary directory's owner-only permissions on Windows.
    with NamedTemporaryFile(dir=target.parent, prefix=".mirror-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        shutil.copyfile(source, staged)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    print(target.resolve())


def save_pair(fig, directory, stem, *, aliases=(), **layout):
    directory.mkdir(exist_ok=True, parents=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for heading in (t for t in ax.texts if t.get_gid() == "panel-heading"):
            np.testing.assert_allclose(heading.get_window_extent(renderer).x0,
                                       ax.yaxis.get_tightbbox(renderer).x0, atol=.01)
    # Optional publication preflight when the QA tools are on PYTHONPATH.
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ModuleNotFoundError as exc:
        if exc.name != "audit_panel_alignment":
            raise
    else:
        if stem != MAIN:
            check = require_matplotlib_panel_alignment(
                fig, json_out=directory / (stem+".alignment.json"), strict=True, **layout)
            print(stem, "alignment", check["verdict"])
    with TemporaryDirectory(dir=directory, prefix=".plug-and-play-") as staging:
        pdf = Path(staging) / (stem+".pdf")
        png = pdf.with_suffix(".png")
        fig.savefig(pdf, dpi=DPI)
        inches = fig.get_size_inches().copy()
        try:
            fig.set_size_inches(np.nextafter(np.rint(inches*DPI)/DPI, np.inf), forward=False)
            fig.savefig(png, dpi=DPI)
        finally:
            fig.set_size_inches(inches, forward=False)
        destinations = [directory]
        if directory.resolve() == DEFAULT_OUT_DIR.resolve() and stem != MAIN:
            destinations.append(PAPER_DIR)
        for dest in destinations:
            dest.mkdir(exist_ok=True, parents=True)
            for name in (stem, *aliases):
                for source in (pdf, png):
                    target = dest / (name + source.suffix)
                    try:
                        publish_copy(source, target)
                    except PermissionError:
                        if dest.resolve() != PAPER_DIR.resolve():
                            raise
                        print(f"WARNING: Windows denied access to {target}. Saving a verified copy.")
                        verified = PAPER_DIR / "verified"
                        verified.mkdir(exist_ok=True)
                        publish_copy(source, verified / target.name)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--goodhart-dir", type=Path, default=GOODHART_DIR)
    parser.add_argument("--stage02-dir", type=Path, default=STAGE02_DIR)
    parser.add_argument("--include-legacy-main", action="store_true")
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()
    p = get_palette(args.palette)
    set_style(p)
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial"})
    docking, cohort, targets, bins = load_data(args.data_dir, args.summary_json)
    if args.include_legacy_main:
        means = docking.groupby(level="arm").mean()
        means.attrs.update(docking.attrs)
        fig = main_figure(means, cohort, targets.sort_index(), p)
        try:
            save_pair(fig, args.out_dir, MAIN)
        finally:
            plt.close(fig)
    fig = supplement(docking, cohort, bins, args.goodhart_dir, p, args.stage02_dir)
    try:
        save_pair(fig, args.out_dir, SUPP, panel_ids=["a", "b", "c", "d1", "d2", "e", "f", "g", "h"],
                  row_groups=[["b", "c"], ["d1", "d2"], ["d2", "e"], ["f", "g", "h"]],
                  column_groups=[])
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
