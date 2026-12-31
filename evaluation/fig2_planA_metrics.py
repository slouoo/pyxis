#!/usr/bin/env python3
"""Build the six-panel Figure 2 dataset from the three-seed Plan A benchmark."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
SEEDS = (42, 43, 44)
ACTIVE_MEDIANS = {"parp1": -10.0, "fa7": -8.5, "5ht1b": -8.7845, "braf": -10.3, "jak2": -9.1}
PYXIS = "part1_v23_feasible_gated"
LANDSCAPE_ARMS = (PYXIS, "genmol", "geam", "graph_grpo")
DEPTH_ARMS = (PYXIS, "genmol", "graph_ga", "hiervae", "genetic_gfn", "geam", "graph_grpo")
RANKS = np.array([1, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 900,
                  1050, 1200, 1400, 1600, 1800, 2000, 2250, 2500, 2750, 3000])
POOL_DTYPE = [("index", "i8"), ("sa", "f8"), ("dds", "f8"), ("strict_q", "?"), ("strict_hit", "?")]
CSV_STEMS = {
    "ds_top5_strict": ("ds_top5_strict", "strict_ds_top5", "ds_top5_mean_strict", "ds_top5pct_strict",
                       "strict_ds_top5pct", "ds_top5_strict_mean", "strict_ds_top5_mean"),
    "strict_hit": ("strict_hit_ratio_pct",),
    "std_hit": ("std_hit_ratio_pct", "standard_hit_ratio_pct", "hit_ratio_pct", "std_hit"),
    "sa": ("sa_raw_mean", "sa_raw", "sa_mean", "sa", "mean_sa_raw"),
    "qed": ("qed_mean", "qed", "mean_qed"),
    "retention": ("strict_hit_retention_pct", "strict_retention_pct", "hit_retention_pct", "retention_pct", "retention"),
}

def summary_rows(folder, table):
    with (folder / f"benchmark5_3seed_{table}.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if str(row.get("in_plan_a", True)).strip().lower() == "true":
                row["arm"] = row.get("arm") or row["arm_key"]
                yield row

def number(row, *names):
    for name in names:
        if name in row:
            value = float(row[name] or "nan")
            return value if np.isfinite(value) else None
    raise KeyError(f"Missing CSV metric, expected one of {names}")

def metrics(row, key, *stats):
    return {f"{key}_{s}": number(row, *(f"{stem}_{s}" for stem in CSV_STEMS[key])) for s in stats}

def summary_panels(folder):
    rows = sorted(summary_rows(folder, "global_mean_sd"),
                  key=lambda r: float(r["strict_hit_ratio_pct_mean"]), reverse=True)
    models = {r["arm"]: r for r in rows}
    if len(rows) != 13 or len(models) != 13:
        raise ValueError("Expected 13 distinct Plan A arms in the global summary")
    pools = [r for r in summary_rows(folder, "per_pool") if r["arm"] in models]
    rates = {(r["arm"], r["target"], int(r["seed"])): float(r["strict_hit_ratio_pct"]) for r in pools}
    top5_ds = {(r["arm"], r["target"], int(r["seed"])): number(r, "ds_top5pct_strict_qual") for r in pools}
    if len(rates) != len(pools):
        raise ValueError("Duplicate (arm, target, seed) in the Plan A per-pool summary")
    pareto, collapse, margins = {}, {}, {}
    paired_top5_ds_deltas = {}
    for arm, row in models.items():
        strict = metrics(row, "strict_hit", "mean", "sd")
        pareto[arm] = {**metrics(row, "ds_top5_strict", "mean", "sd"), **strict,
                       **metrics(row, "sa", "mean"), **metrics(row, "qed", "mean")}
        collapse[arm] = {**metrics(row, "std_hit", "mean", "sd"), **strict, **metrics(row, "retention", "mean")}
        std = collapse[arm]["std_hit_mean"]
        collapse[arm]["drop_pct"] = 100.0 * (1.0 - strict["strict_hit_mean"] / max(std, 1e-9))
        if arm == PYXIS:
            continue
        points = [dict(target=t, seed=s, delta_pp=rates[PYXIS, t, s] - rates[arm, t, s])
                  for t in TARGETS for s in SEEDS]
        deltas = [p["delta_pp"] for p in points]
        margins[arm] = dict(points=points, median_delta_pp=np.median(deltas), mean_delta_pp=np.mean(deltas),
                            wins_of_15=sum(d > 0 for d in deltas), p_wilcoxon=number(row, "p_wilcoxon_strict"),
                            p_wilcoxon_top5_ds=number(row, "p_wilcoxon_top5_ds"))
        paired_top5_ds_deltas[arm] = [
            {"target": t, "seed": s, "delta": top5_ds[arm, t, s] - top5_ds[PYXIS, t, s]}
            for t in TARGETS for s in SEEDS
        ]
    return dict(planA_arms=list(models), labels={arm: r["model_label"] for arm, r in models.items()},
                panel_a_pareto=pareto, panel_b_collapse=collapse, panel_c_paired_margin=margins,
                paired_top5_ds_deltas=paired_top5_ds_deltas)

@lru_cache(maxsize=65536)
def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), canonical=True, isomericSmiles=False)

def read_pool(root, arm, target, seed):
    path = root / "runs" / arm / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
    rows, scaffolds = [], set()
    with path.open(encoding="utf-8") as src:
        for line in filter(str.strip, src):
            r = json.loads(line)
            smiles = r.get("smiles")
            if r.get("status") != "ok" or not isinstance(smiles, str) or not smiles.strip():
                continue
            try:
                ds, qed, sa = map(float, (r["docking_affinity"], r["qed"], r["sa_raw"]))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if -30.0 <= ds <= 50.0 and 0.0 <= qed <= 1.001 and 0.0 <= sa <= 10.5:
                dds, strict_q = ds - ACTIVE_MEDIANS[target], qed > 0.7 and sa < 3.0
                hit = strict_q and dds < 0.0
                rows.append((int(r.get("success_index") or 10**9), sa, dds, strict_q, hit))
                if hit:
                    scaffolds.add(scaffold(smiles.strip()))
    rows.sort(key=lambda row: row[0])
    return np.array(rows, dtype=POOL_DTYPE), len(scaffolds - {None, ""})

def landscape(pool):
    """The density axes follow histogram2d order, density[sa_bin][dds_bin]."""
    sa, dds = pool["sa"], pool["dds"]
    sa_edges, dds_edges = np.linspace(1.0, 5.2, 65), np.linspace(-4.2, 3.8, 65)
    hist = np.histogram2d(sa, dds, bins=(sa_edges, dds_edges))[0]
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(hist, 1, mode="edge"), (3, 3))
        hist = windows.mean(axis=(-2, -1))
    else:
        hist = gaussian_filter(hist, sigma=1.2)
    if not hist.any():
        raise ValueError("No molecules fall inside the Panel D density grid")
    density = hist / hist.sum()
    ordered = np.sort(density.ravel())[::-1]
    level_50, level_80 = ordered[np.searchsorted(ordered.cumsum(), [0.5, 0.8])]
    return dict(sa_centers=((sa_edges[:-1] + sa_edges[1:]) / 2).tolist(),
                dds_centers=((dds_edges[:-1] + dds_edges[1:]) / 2).tolist(),
                density=density.round(6).tolist(), level_50=level_50, level_80=level_80,
                median_sa=np.median(sa), median_dds=np.median(dds), n_molecules=len(pool),
                pct_sa_and_dds_quadrant=100 * ((sa < 3.0) & (dds < 0.0)).mean(),
                pct_strict_hit=100 * pool["strict_hit"].mean())

def rank_depth(seeds):
    curves = [np.sort(pool["dds"][pool["strict_q"]]) for pool in seeds]
    indices = RANKS[RANKS <= min(map(len, curves))] - 1
    samples = np.array([curve[indices] for curve in curves])
    missing = [None] * (len(RANKS) - len(indices))
    hits = [pool["strict_hit"].sum() for pool in seeds]
    return dict(ranks=RANKS.tolist(), mean=samples.mean(axis=0).tolist() + missing,
                sd=samples.std(axis=0, ddof=1).tolist() + missing, strict_hit_count_mean=np.mean(hits),
                strict_hit_count_sd=np.std(hits, ddof=1), strict_qual_count_mean=np.mean([len(c) for c in curves]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, required=True, help="Experiment root containing runs/")
    parser.add_argument("--summary-dir", type=Path, required=True, help="Directory containing the two summary CSVs")
    parser.add_argument("--out-json", type=Path, required=True, help="Output Figure 2 JSON path")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    data = summary_panels(args.summary_dir)
    landscapes, depths, scaffolds = {}, {}, {}
    for arm in data["planA_arms"]:
        seed_pools, counts = [], []
        for seed in SEEDS:
            pools = [read_pool(args.exp_dir, arm, target, seed) for target in TARGETS]
            seed_pools.append(np.concatenate([pool for pool, _ in pools]))
            counts.append([n for _, n in pools])
        seed_means = np.mean(counts, axis=1)
        scaffolds[arm] = dict(mean=seed_means.mean(), sd=seed_means.std(ddof=1),
                              per_target_mean=dict(zip(TARGETS, np.mean(counts, axis=0).tolist())))
        if arm in LANDSCAPE_ARMS:
            landscapes[arm] = landscape(np.concatenate(seed_pools))
        if arm in DEPTH_ARMS:
            depths[arm] = rank_depth(seed_pools)
    data.update(panel_d_landscape={a: landscapes[a] for a in LANDSCAPE_ARMS},
                panel_e_rank_depth={a: depths[a] for a in DEPTH_ARMS}, panel_f_strict_scaffolds=scaffolds)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                             encoding="utf-8")
    print("Panel E strict hits/seed (mean +/- SD) |", ", ".join(
        f"{a}={depths[a]['strict_hit_count_mean']:.2f} +/- {depths[a]['strict_hit_count_sd']:.2f}" for a in DEPTH_ARMS))
    print("Panel F mean strict-hit scaffolds/pool |", ", ".join(f"{a}={v['mean']:.2f}" for a, v in scaffolds.items()))

if __name__ == "__main__":
    main()
