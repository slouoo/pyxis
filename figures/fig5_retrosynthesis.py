"""Plot retrosynthesis for the Fig. 2d–g deep-binding cohort and cross-generator transfer."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import figS4_transfer_ext as transfer
else:
    import figS4_transfer_ext as transfer
if __package__:
    from figures._helpers import fig5_retro_base as retro
else:
    from _helpers import fig5_retro_base as retro
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette


OUTPUT_STEM = "Fig5_pyxis_v2_airy_retrosynthesis"


# Fig. 2d–g selects models by Top-5% strict DS ≤ −10.0 kcal/mol, before pooling molecules.
MODEL_ORDER_5 = ["Pyxis", "Saturn", "GenMol", "Graph GA", "GEAM"]
MODEL_STYLES_5 = {
    # Line width, marker, marker size, line style, marker edge width (0 = solid), drawing order
    "Pyxis": (1.35, "o", 3.5, "-", 0, 6),
    "Saturn": (1.15, "p", 3.7, "--", 0.85, 5),
    "GenMol": (1.15, "s", 3.1, "-", 0, 4),
    "Graph GA": (1.15, "^", 3.7, "-.", 0.85, 4),
    "GEAM": (1.15, "D", 3.2, ":", 0.80, 4),
}


def plot_model_curve(ax, x, y, model, colors):
    lw, marker, ms, ls, mew, zorder = MODEL_STYLES_5[model]
    color = colors[model]
    ax.plot(x, y, color=color, lw=lw, marker=marker, ms=ms, ls=ls,
            mfc=color if mew == 0 else "white", mec=color, mew=mew, zorder=zorder, label=model)


def model_colors(p):
    return {
        "Pyxis": p["HERO"], "Saturn": p["SLATE"], "GenMol": p["PRIMARY"],
        "Graph GA": p["TEAL"], "GEAM": p["WARN"],
    }


def load_retro(directory):
    molecules = pd.read_csv(directory / "retrosynthesis_all_molecules_enriched.csv")
    summary = pd.read_csv(directory / "retrosynthesis_summary_by_cohort.csv")
    extended = pd.read_csv(directory / "fig5_8model_extended_summary.csv")
    ext_strict = extended.loc[extended.cohort == "strict_top500"].set_index("model").loc[MODEL_ORDER_5]
    budget = pd.read_csv(directory / "budgeted_solvable_clusters_8model.csv")
    return (
        molecules.loc[molecules.model.isin(MODEL_ORDER_5)],
        summary.loc[summary.model.isin(MODEL_ORDER_5)],
        ext_strict,
        budget.loc[budget.model.isin(MODEL_ORDER_5)],
    )


def series_count(smiles):
    """Butina clusters of solved molecules at Morgan Tanimoto similarity 0.4."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    if len(smiles) < 2:
        return len(smiles)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    dist = [1-s for i in range(1, len(fps))
            for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    return len(Butina.ClusterData(dist, len(fps), .6, isDistData=True))


def solved_series(random, python):
    arms = [transfer.REF, transfer.GG_PLUGIN]
    groups = [random.loc[(random.arm == a) & (random.target == t) & random.is_solved,
                         "canon_smiles"].tolist() for a in arms for t in transfer.TARGETS]
    if python is None and importlib.util.find_spec("rdkit"):
        counts = list(map(series_count, groups))
    else:
        # The base Anaconda interpreter may have Matplotlib but no RDKit.
        python = python or Path(sys.prefix) / "envs/pmmg3/python.exe"
        if not python.is_file():
            raise RuntimeError("Supply --rdkit-python pointing to an interpreter with RDKit")
        code = inspect.getsource(series_count) + (
            "\nimport sys, json\nprint(json.dumps(list(map(series_count, json.load(sys.stdin)))))"
        )
        result = subprocess.run([str(python), "-c", code], input=json.dumps(groups),
                                stdout=subprocess.PIPE, text=True, check=True)
        counts = json.loads(result.stdout)
    frame = pd.DataFrame(np.reshape(counts, (2, -1)), index=arms, columns=transfer.TARGET_LABELS)
    transfer.report("5h | Solved series per target", frame)
    return frame.mean(axis=1)


def load_goodhart(goodhart_dir, strict, python):
    drift_df = pd.read_csv(goodhart_dir / "trajectory_drift.csv")
    pools = transfer.read_pools(goodhart_dir)
    top = pd.read_csv(goodhart_dir / "strict_top500_with_features.csv")
    random = pd.read_csv(goodhart_dir / "random_strict_300_audit.csv")
    rb = pd.read_csv(goodhart_dir / "ringbreaker_cross_eval.csv")
    keys = ["arm", "target", "seed"]
    pooled = random.groupby(keys).is_solved.agg(["mean", "size"])
    check = pools.set_index(keys).loc[pooled.index]
    pd.testing.assert_index_equal(check.index, pools.set_index(keys).sort_index().index)
    np.testing.assert_allclose(check.solved_pct, pooled["mean"] * 100)
    np.testing.assert_array_equal(check.n, pooled["size"])
    arms = transfer.AUDIT_ARMS
    by_arm = pools.groupby("arm")
    profile = by_arm[["strict_hit_pct", "solved_pct", "net_solvable_strict_pct"]].mean().loc[arms]
    seeds = pools.groupby(["arm", "seed"])[["strict_hit_pct", "solved_pct"]].mean()
    profile["strict_sd"] = seeds.strict_hit_pct.groupby(level="arm").std()
    profile["solved_sd"] = seeds.solved_pct.groupby(level="arm").std()
    profile[["k", "n"]] = top.groupby("arm").is_solved.agg(["sum", "count"])
    profile["top500"] = top.groupby("arm").is_solved.mean() * 100
    np.testing.assert_allclose(profile.top500, strict.loc[arms, "solved_pct"])
    transfer.report("5h | Selection-free profile (%)", profile.iloc[[0, 1, 3, 5]])
    series = solved_series(random, python)
    print("5h | Mean series", series.to_dict(), f"ratio {series.iloc[0]/series.iloc[1]:.1f}×")

    rb_counts = rb.groupby("arm").rb_solved.agg(["sum", "count"])

    features = top.assign(alerts=1-top.clean_alerts).groupby("arm")[
        ["unprec_ring_chembl", "is_macro_ge8", "alerts"]].mean().loc[arms] * 100
    transfer.report("5i | Strict Top-500 (%)", features)
    print(f"5i | Ring ratio {features.iloc[-1,0]/features.iloc[0,0]:.1f}×")
    return profile, rb_counts, features, drift_df


PYXIS, CHEM, RAT, ORIG, _, PLUGIN = transfer.AUDIT_ARMS
WINDOWS = ["0–0.6k", "0.6–1.2k", "1.2–1.8k", "1.8–2.4k", "2.4–3.0k"]


def panel_g_drift(left, right, drift_df, p):
    styles = [(PYXIS, "Pyxis (Full)", p.get("ACCENT", p["HERO"]), 1.30, "o", 3.4, "-", 0),
              (CHEM, "ChemTSv2 +P", p["PRIMARY"], 1.15, "D", 3.4, "--", 0.85),
              (RAT, "RationaleRL +P", p["TEAL"], 1.15, "^", 3.7, ":", 0.85),
              (PLUGIN, "Graph GA +P", p["WARN"], 1.25, "s", 3.2, "-", 0)]
    curves = drift_df.groupby(["arm", "chunk"])[["boundary_pack_25_30_pct", "unprec_ring_pct"]].mean()
    for ax, col, ylabel, limit, ticks in [
        (left, "boundary_pack_25_30_pct", "SA 2.5–3.0 (%)", 116, [0, 25, 50, 75, 100]),
        (right, "unprec_ring_pct", "Absent rings (%)", 25, [0, 5, 10, 15, 20, 25]),
    ]:
        for arm, name, color, lw, marker, ms, ls, mew in styles:
            y = curves.loc[arm, col].reindex(range(5))
            ax.plot(y.index, y, color=color, lw=lw, marker=marker, ms=ms, ls=ls,
                    mfc=color if mew == 0 else "white", mec=color, mew=mew, label=name)
            if arm in (PYXIS, PLUGIN):
                dy = -8 if ax is left and arm == PYXIS else 5
                for chunk in (0, 4):
                    ax.annotate(f"{y[chunk]:.1f}", (chunk, y[chunk]), xytext=(0, dy),
                                textcoords="offset points", ha="center", fontsize=5.2,
                                weight="bold", color=color)
        ax.set(ylabel=ylabel, ylim=(0, limit), yticks=ticks, xlim=(-.35, 4.35))
        ax.set_xticks(range(5), WINDOWS, rotation=25, ha="right", rotation_mode="anchor", fontsize=5.1)
        ax.tick_params(axis="y", labelsize=5.4, pad=1)
    left.legend(loc="upper left", ncol=2, fontsize=4.7, columnspacing=0.65, handlelength=1.5,
                handletextpad=0.35, labelspacing=0.2, frameon=False)


def wilson(k, n):
    k, n = int(k), int(n)
    ci = binomtest(k, n).proportion_ci(confidence_level=.95, method="wilson")
    pct = 100*k/n
    return pct, max(0, pct-100*ci.low), max(0, 100*ci.high-pct)


def load_stage02(directory):
    means, effects = transfer.stage02_effects(directory)
    rb = pd.read_csv(directory / "ringbreaker_summary.csv")
    failed = rb.loc[(rb.arm == "B100") & (rb.uspto_is_solved == "false")].set_index(
        "host", verify_integrity=True)

    def rescue(host, expected_n):
        row = failed.loc[host]
        if (row.rb_rescued, row.rb_ok, row.n_rows) != (0, expected_n, expected_n):
            raise ValueError(f"Unexpected RingBreaker evaluation for {host}.")
        return f"{row.rb_rescued}/{row.rb_ok}"

    note = f"QED+SA gate rescue:\n{rescue('graph_ga', 36)} GG, {rescue('rationalerl', 51)} RatRL"
    print("5i |", note)
    return means, effects, note


def panel_h_stage02(h1, h2, stage02, rates, p):
    from decimal import Decimal, ROUND_HALF_UP

    means, effects, _ = stage02
    hosts = [("chemtsv2", "ChemTSv2", p["PRIMARY"]), ("rationalerl", "RatRL", p["TEAL"]),
             ("graph_ga", "Graph GA", p["WARN"])]
    for ax, metric, reference, ylabel, ceiling, step in [
        (h1, transfer.RANDOM, rates.loc[transfer.REF, "solved_pct"], "Random strict solved (%)", 108, 25),
        (h2, transfer.YIELD, rates.loc[transfer.REF, "net_solvable_strict_pct"], "Pool solvable yield (%)", 21.5, 5),
    ]:
        ax.set(xlim=(-.53, 2.53), ylim=(0, ceiling), yticks=np.arange(5)*step)
        ax.set_ylabel(ylabel, fontsize=6.2, labelpad=1.8)
        ax.set_xticks(range(3), [name for _, name, _ in hosts], fontsize=5.1,
                      rotation=30, rotation_mode="anchor", ha="right")
        ax.tick_params(axis="y", labelsize=5.3, pad=1)
        ax.axhline(reference, color=p["HERO"], lw=.9, ls="--")
        ax.annotate(f"Pyxis {reference:.1f}%", (2.45 if ax is h1 else -.4, reference),
                    xytext=(0, 1.8), textcoords="offset points",
                    ha="right" if ax is h1 else "left", va="bottom",
                    color=p["HERO"], fontsize=4.9, weight="bold")
        printed = []
        for j, (host, _, color) in enumerate(hosts):
            pair = means.loc[host, metric].loc[["B000", "B100"]]
            for k, val in enumerate(pair):
                x = j + (.24 if k else -.24)
                ax.bar(x, val, .418, color=mpl.colors.to_rgba(color, .95 if k else .35),
                       edgecolor="none" if k else color, lw=.75)
                # Match the two-decimal yield summary without rounding the bar heights.
                label = (str(Decimal(f"{val:.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
                         if ax is h2 else f"{val:.1f}")
                printed.append(label)
                ax.annotate(label, (x, val), xytext=(.55 if k else -.55, 2.2 if ax is h1 else 1.2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=4.9, color=p["TEXT_SUB"])
            row = effects.loc[(metric, host)]
            if row.star:
                gg = host == "graph_ga"
                unit = " pp" if gg else ""
                gain = transfer.effect_label(row, unit)
                anchor = reference if ax is h2 and gg else pair.max()
                ax.annotate(gain, (j, anchor), xytext=(0, 1.8 if gg and ax is h2 else 8.5), textcoords="offset points",
                            ha="center", va="bottom", weight="bold", fontsize=5.4,
                            color=p["WARN_DARK"] if gg else color)
        print(f"5h | {ylabel} | Pyxis {reference:.1f}% |", " / ".join(printed))

    slate = p["SLATE"]
    handles = [
        mpl.patches.Patch(facecolor=mpl.colors.to_rgba(slate, .35), edgecolor=slate,
                          lw=.75, label="QED gate"),
        mpl.patches.Patch(facecolor=mpl.colors.to_rgba(slate, .95), edgecolor="none",
                          label="QED + SA gate"),
    ]
    h1.legend(handles=handles, loc="lower center", bbox_to_anchor=(1.20, 1.02),
              fontsize=5.2, ncol=2, borderpad=0, borderaxespad=0, frameon=False)


def panel_c(ax, budget, p, colors):
    ks = [10, 25, 50, 100]
    xs = np.arange(len(ks))
    curves = budget.pivot(index="K", columns="model", values="pre_cov_mean").loc[ks]
    for model in MODEL_ORDER_5:
        plot_model_curve(ax, xs, curves[model], model, colors)
        if model in ("Pyxis", "Saturn"):
            end = curves.at[100, model]
            ax.annotate(f"{end:.1f}", (xs[-1], end), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=5.3,
                        weight="bold" if model == "Pyxis" else "normal",
                        color=p["HERO_DARK"] if model == "Pyxis" else p["SLATE"])
    ax.set(xlim=(-0.22, 3.55), xticks=xs, xticklabels=[str(k) for k in ks],
           xlabel="Top-K strict hits / target",
           ylim=(0, 34), yticks=[0, 10, 20, 30], ylabel="Solvable series / target")
    ax.legend(loc="upper left", ncol=1, fontsize=4.9, handlelength=1.55,
              labelspacing=0.22, frameon=False)


def panel_i(left, right, rb_counts, features, note, p):
    arms = [PYXIS, ORIG, PLUGIN]
    colors = [p["HERO"], p["SLATE"], p["WARN"]]
    for j, (arm, c) in enumerate(zip(arms, colors)):
        pct, lo, hi = wilson(*rb_counts.loc[arm])
        left.barh(j, pct, height=0.56, color=c, xerr=[[lo], [hi]], ecolor=p["INK"],
                  error_kw=dict(elinewidth=0.65, capsize=1.6, capthick=0.65))
        left.text(pct + hi + 2.2, j, f"{pct:.0f}%", va="center", ha="left",
                  fontsize=5.2, weight="bold", color=p["INK"])
    left.set_yticks([0, 1, 2], ["Pyxis", "GG Orig.", "GG +P"], fontsize=5.3)
    left.set_ylim(2.55, -0.55)
    left.xaxis.labelpad = 5.5
    left.get_yticklabels()[0].set(weight="bold", color=p["HERO"])
    left.set(xlim=(0, 114), xticks=[0, 25, 50, 75, 100], xlabel="RingBreaker solved (%)")
    left.spines[["top", "right"]].set_visible(False)

    # Both sources already report percentages, in the same metric order.
    rows = ["Pyxis", "ChemTSv2 +P", "RationaleRL +P", "GG Orig.", "GG +P"]
    columns = ["Absent\nrings", "≥8-ring", "PAINS /\nBrenk"]
    metrics = ["unprec_ring_chembl", "is_macro_ge8", "alerts"]
    values = features.loc[[PYXIS, CHEM, RAT, ORIG, PLUGIN], metrics].to_numpy(dtype=float)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "anomalies", ["#F7F8FA", "#F4D5D3", "#E28382", "#B53848"]
    )
    right.pcolormesh(np.arange(4)-.5, np.arange(6)-.5, values, cmap=cmap, vmin=0, vmax=35)
    right.invert_yaxis()
    for x in range(1, len(columns)):
        right.axvline(x - 0.5, color="white", lw=1.5)
    for y in range(1, len(rows)):
        right.axhline(y - 0.5, color="white", lw=1.5)
    for (y, x), val in np.ndenumerate(values):
        color = "white" if val >= 20 else p["MUTED"] if val == 0 else p["INK"]
        right.text(x, y, f"{val:.1f}%", ha="center", va="center", fontsize=5.1,
                   weight="bold" if val >= 20 else "normal", color=color)
    right.set_xticks(range(len(columns)), columns, fontsize=5.2)
    right.set_xlabel("Strict Top-500 anomalies (%)", fontsize=6.4, labelpad=2.0)
    right.set_yticks(range(len(rows)), rows, fontsize=5.3)
    for y, tick in enumerate(right.get_yticklabels()):
        tick.set(weight="bold" if y == 0 else "normal", color=p["HERO"] if y == 0 else p["INK"])
    right.tick_params(length=0)
    right.spines[:].set_visible(False)


def highlight_ticks(ax, p):
    ax.get_xticklabels()[0].set(weight="bold", color=p["HERO"])


def panel_a(ax, summary, p, colors):
    xs = np.arange(len(MODEL_ORDER_5))
    w, gap = 0.36, 0.025
    for strict, cohort in enumerate(("std_top500", "strict_top500")):
        table = summary.loc[summary.cohort == cohort].set_index("model").loc[MODEL_ORDER_5]
        for x, (model, val) in zip(xs, table.solved_pct.items()):
            pos = x + (2*strict-1)*(w+gap)/2
            color = colors[model]
            ax.bar(pos, val, w, color=mpl.colors.to_rgba(color, .95 if strict else .38),
                   edgecolor="none" if strict else color, lw=.7)
            ax.text(pos, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=5.2,
                    weight="bold" if x == 0 else "normal",
                    color=p["HERO_DARK"] if x == 0 else p["TEXT_SUB"])
    steps = table.mean_steps_solved
    ax.set_xticks(xs, [f"{name}\n({step:.2f})" if pd.notna(step) else name
                       for name, step in zip(MODEL_ORDER_5, steps)], fontsize=5.5)
    highlight_ticks(ax, p)
    ax.set(xlim=(-0.58, 4.58), ylim=(0, 108), ylabel="Solved (%)")
    slate = p["SLATE"]
    handles = [
        mpl.patches.Patch(facecolor=mpl.colors.to_rgba(slate, .38), edgecolor=slate,
                          lw=.7, label="Standard Top-500"),
        mpl.patches.Patch(facecolor=mpl.colors.to_rgba(slate, .95), edgecolor="none",
                          label="Strict Top-500"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=5.4, frameon=False)


def panel_b5(ax, ext_strict, molecules, p, colors):
    strict = molecules.loc[molecules.cohort == "strict_top500"]
    clean_solved = strict.is_solved & ~strict.unprec_ring & ~strict.macro_ge8 & ~strict.has_alert
    clean_strict_solved_pct = 100 * clean_solved.groupby(strict.model).mean().loc[MODEL_ORDER_5]
    labels = {
        "Pyxis": ((-4, 12), "center", "bottom"),
        "Saturn": ((4, 15), "center", "bottom"),
        "GenMol": ((0, 10), "center", "bottom"),
        "Graph GA": ((0, -11), "center", "top"),
        "GEAM": ((0, 13), "center", "bottom"),
    }
    emphasis = {"Pyxis": p["HERO_DARK"]}
    for model in MODEL_ORDER_5:
        row = ext_strict.loc[model]
        point = (row.solved_butina_per_target, clean_strict_solved_pct[model])
        abs_ds = -float(row.mean_ds)
        offset, ha, va = labels[model]
        size = 75 + 210 * max(0.0, abs_ds - 10.25)
        if model == "Pyxis":
            ax.scatter(*point, s=size, facecolor=mpl.colors.to_rgba(colors["Pyxis"], 0.90),
                       edgecolor="white", lw=0.95, zorder=5)
        else:
            ax.scatter(*point, s=size, facecolor=mpl.colors.to_rgba(colors[model], 0.38),
                       edgecolor=colors[model], lw=1.15, zorder=2)
        ax.annotate(f"{model} ({row.mean_ds:.1f})".replace("-", "−"), point, xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=5.2, weight="bold" if model in emphasis else "normal",
                    color=emphasis.get(model, p["TEXT_SUB"]))
    ax.set(xlim=(4, 32), ylim=(20, 92), xticks=[5, 10, 15, 20, 25, 30],
           yticks=[30, 50, 70, 90], xlabel="Solved series / target", ylabel="Clean strict solved (%)")
    ax.grid(False, axis="x")
    ax.grid(False)
    ax.text(0.02, 0.03, "Bubble size: −Mean DS (kcal/mol)", transform=ax.transAxes,
            fontsize=4.9, style="italic", color=p["MUTED"])


def panel_d(ax, standard, p, colors):
    ax.axvline(1.5, ymax=.68, ls="--", lw=.7, color=p["MUTED"])
    ax.text(-.22, 3, "Strict SA < 3.0", style="italic", fontsize=4.9, color=p["MUTED"])
    for model in MODEL_ORDER_5:
        g = standard.loc[standard.model == model]
        bins = pd.cut(g.sa, [-np.inf, 2.5, 3, 3.5, np.inf], right=False, labels=False)
        stats = g.groupby(bins).is_solved.agg(["mean", "size"]).reindex(range(4))
        values = 100*stats["mean"].where(stats["size"] >= 10)
        plot_model_curve(ax, values.index, values, model, colors)
        if model == "Pyxis":
            for j, offset in enumerate([(2, 6.5), (0, 6.5), (0, 6.5), (0, 6.5)]):
                ax.annotate(f"{values[j]:.1f}%", (j, values[j]), xytext=offset,
                            textcoords="offset points", ha="center", va="bottom",
                            color=p["HERO_DARK"], weight="bold", fontsize=5.1, bbox=None)
    ax.set(xlim=(-.3, 3.3), ylim=(-5, 114), yticks=range(0, 101, 20),
           xlabel="Synthetic accessibility (SA) bin", ylabel="Solved (%)")
    ax.set_xticks(range(4), ["SA < 2.5", "2.5–3.0", "3.0–3.5", "≥ 3.5"])
    ax.legend(loc="upper right", ncol=1, fontsize=4.9, handlelength=1.55,
              labelspacing=0.22, frameon=False)


def panel_e(ax, unique, p):
    bins = pd.cut(unique.brics_bond_ratio.clip(0.0, 1.0), [-0.01, 0.25, 0.50, 0.75, 1.01], right=False, labels=False)
    stock = unique.groupby(bins).brics_frags_in_stock_pct.mean().reindex(range(4))
    for j, key in enumerate(["HERO_SOFT", "HERO_MID", "HERO_LIGHT", "HERO"]):
        solved = unique.loc[bins == j, "is_solved"]
        val, lo, hi = wilson(solved.sum(), len(solved))
        bars = ax.bar(j, val, .68, color=p[key], yerr=[[lo], [hi]], capsize=2,
               error_kw=dict(elinewidth=.7, ecolor=p["INK"]))
        if j == 0:
            ax.text(0.18, val + 0.8, f"{val:.1f}%", ha="left", va="bottom", fontsize=5.1)
        else:
            ax.text(j, val+hi+.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.1)
    line, = ax.plot(range(4), stock, color=p["PRIMARY_DARK"], lw=1.20, marker="D",
                    ms=3.5, mfc="white", mec=p["PRIMARY_DARK"], mew=0.90, zorder=5)
    ax.legend([bars, line], ["Route solved", "ZINC blocks"], loc="upper left",
              bbox_to_anchor=(0, .89), fontsize=4.9, frameon=False, labelspacing=.2)
    rho, prob = spearmanr(unique.brics_bond_ratio, unique.is_solved.astype(int))
    exponent = int(np.floor(np.log10(max(prob, np.finfo(float).tiny)))) + 1
    ax.text(.02, .98, rf"Spearman $\rho = {rho:+.2f}$ ($P < 10^{{{exponent}}}$)", transform=ax.transAxes,
            va="top", fontsize=5.3, weight="bold", color=p["HERO_DARK"])
    ax.set(ylim=(0, 108), yticks=range(0, 101, 20), ylabel="Rate (%)", xlabel="BRICS cleavable bond ratio (%)")
    ax.set_xticks(range(4), ["0–25%", "25–50%", "50–75%", "≥ 75%"])


def make_figure(molecules, summary, ext_strict, budget, means, audit, stage02, p):
    retro.set_style(p)
    mpl.rcParams.update({
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial",
        "axes.grid": False, "mathtext.default": "regular",
        "axes.labelsize": 6.8, "axes.labelpad": 2.5, "legend.fontsize": 5.4,
        "xtick.labelsize": 5.7, "ytick.labelsize": 5.7,
    })
    fig = plt.figure(figsize=(180 / 25.4, 198 / 25.4))
    top_gs = fig.add_gridspec(
        1, 2, left=0.068, right=0.982, top=0.964, bottom=0.784,
        width_ratios=[1.12, 1.00], wspace=0.22,
    )
    mid1_gs = fig.add_gridspec(
        1, 3, left=0.068, right=0.982, top=0.706, bottom=0.526,
        width_ratios=[1.00, 1.00, 1.00], wspace=0.26,
    )
    mid2_gs = fig.add_gridspec(
        1, 2, left=0.068, right=0.982, top=0.440, bottom=0.268,
        width_ratios=[0.95, 2.05], wspace=0.24,
    )
    bot_gs = fig.add_gridspec(
        1, 2, left=0.068, right=0.982, top=0.184, bottom=0.057,
        width_ratios=[1.22, 1.78], wspace=0.24,
    )
    sub_g = mid2_gs[1].subgridspec(1, 2, wspace=0.26)
    sub_h = bot_gs[0].subgridspec(1, 2, wspace=0.38)
    sub_i = bot_gs[1].subgridspec(1, 2, width_ratios=[0.78, 1.22], wspace=0.44)
    a, b = [fig.add_subplot(top_gs[j]) for j in range(2)]
    c, d, e = [fig.add_subplot(mid1_gs[j]) for j in range(3)]
    f = fig.add_subplot(mid2_gs[0])
    g1, g2 = [fig.add_subplot(sub_g[j]) for j in range(2)]
    h1, h2 = [fig.add_subplot(sub_h[j]) for j in range(2)]
    i1, i2 = [fig.add_subplot(sub_i[j]) for j in range(2)]
    for ax in fig.axes:
        ax.tick_params(length=2.3, pad=2)

    unique = molecules.drop_duplicates("canon_smiles")
    colors = model_colors(p)
    standard = molecules.loc[molecules.cohort == "std_top500"]
    panel_a(a, summary, p, colors)
    panel_b5(b, ext_strict, molecules, p, colors)
    panel_c(c, budget, p, colors)
    panel_d(d, standard, p, colors)
    panel_e(e, unique, p)

    transfer.top_bars(f, means, p)
    rationale_x = transfer.HOSTS.index("RationaleRL")
    for label in f.texts:
        label.set_fontsize(5.1)
        center, _ = label.get_position()
        if label.get_text().replace(".", "", 1).isdigit():
            if abs(center - rationale_x) < 1e-6:
                label.set_x(center - .04)
            elif rationale_x < center < rationale_x + .5:
                label.set_x(center + .04)
    f.set_xticks(range(3), transfer.HOSTS)
    transfer.legend(f, loc="upper left", fontsize=5.3, frameon=False)

    rates, rb_counts, features, drift_df = audit
    panel_g_drift(g1, g2, drift_df, p)
    panel_h_stage02(h1, h2, stage02, rates, p)
    panel_i(i1, i2, rb_counts, features, stage02[2], p)

    headings = [
        (a, "a  Retrosynthetic solvability"),
        (b, "b  Clean solvability & series"),
        (c, "c  Budgeted solvable series"),
        (d, "d  SA-stratified solvability"),
        (e, "e  BRICS cleavability & stock"),
        (f, "f  Cross-paradigm strict hit gain"),
        (g1, "g  SA-score distortion over search"),
        (h1, "h  Controlled SA-gating pressure"),
        (i1, "i  RingBreaker & structural anomalies"),
    ]
    for ax, title in headings:
        transfer.aligned_heading(ax, title, 15 if ax in (h1, i1) else 5.5, p)
    for axes, edge in [((a, c, f, h1), "x0"), ((b, e, g2, i2), "x1")]:
        positions = [getattr(ax.get_position(), edge) for ax in axes]
        np.testing.assert_allclose(positions, positions[0], atol=1e-9)
    for ax in fig.axes:
        np.testing.assert_allclose(ax.get_position().bounds,
                                   ax.get_subplotspec().get_position(fig).bounds, atol=1e-9)
    return fig


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retro-dir", type=Path, default=transfer.BASE / "retrosynthesis_aizynth_8model_20261212")
    parser.add_argument("--plugin-dir", type=Path, default=transfer.DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=transfer.DEFAULT_OUT_DIR)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    parser.add_argument("--goodhart-dir", type=Path, default=transfer.GOODHART_DIR)
    parser.add_argument("--rdkit-python", type=Path, help="Optional separate interpreter for series clustering")
    parser.add_argument("--stage02-dir", type=Path, default=transfer.STAGE02_DIR)
    args = parser.parse_args()
    stage02 = load_stage02(args.stage02_dir)
    molecules, summary, ext_strict, budget = load_retro(args.retro_dir)
    docking, cohort, _, _ = transfer.load_data(args.plugin_dir)
    means = docking.groupby(level="arm").mean()
    means.attrs.update(docking.attrs)
    audit = load_goodhart(args.goodhart_dir, cohort.loc["strict_top500"], args.rdkit_python)
    fig = make_figure(molecules, summary, ext_strict, budget, means, audit, stage02, get_palette(args.palette))
    try:
        # Each nested pair has its own gutter. Different row ratios share
        # outer edges but do not form equal-width columns.
        transfer.save_pair(fig, args.out_dir, OUTPUT_STEM, aliases=["Fig5_pyxis_retrosynthesis_and_transfer"],
                           panel_ids=["a", "b", "c", "d", "e", "f", "g1", "g2", "h1", "h2", "i1", "i2"],
                           row_groups=[["a", "b"], ["c", "d", "e"], ["f", "g1"], ["g1", "g2"],
                                       ["h1", "h2"], ["h2", "i1"], ["i1", "i2"]],
                           column_groups=[])
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
