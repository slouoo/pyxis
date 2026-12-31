"""Summarize paired Benchmark5 runs across targets and random seeds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from pyxis.config import BENCHMARK5_TARGETS, BENCHMARK5_ACTIVE_MEDIANS
from evaluation.evaluate_benchmark5 import evaluate_pool_benchmark5, _load_scores

FLAGSHIP = "part1_v23_feasible_gated"
PLAN_A_ARMS = [FLAGSHIP, "genmol", "graph_ga", "hiervae", "geam", "genetic_gfn", "augmented_memory",
               "graph_grpo", "rationalerl", "reinvent", "freed", "mood", "rxnflow"]
ALL19_ARMS = [*PLAN_A_ARMS, "saturn", "gegl", "drugex", "mars", "ga_d", "morld"]
MODEL_LABELS = {
    FLAGSHIP: "Pyxis", "genmol": "GenMol", "graph_ga": "Graph GA", "hiervae": "HierVAE", "geam": "GEAM",
    "genetic_gfn": "Genetic GFN", "augmented_memory": "Augmented Memory", "graph_grpo": "Graph-GRPO",
    "rationalerl": "RationaleRL", "reinvent": "REINVENT4", "freed": "FREED", "mood": "MOOD", "rxnflow": "RxnFlow",
    "saturn": "Saturn", "gegl": "GEGL", "drugex": "DrugEx", "mars": "MARS", "ga_d": "GA+D", "morld": "MORLD",
}
METRICS = ["strict_hit_ratio_pct", "standard_hit_ratio_pct", "strict_retention_pct", "ds_mean",
           "ds_top5pct_all", "ds_top5pct_std_qual", "ds_top5pct_strict_qual", "le_pos_mean", "mw_mean",
           "qed_mean", "sa_mean", "unique_scaffolds", "novel_standard_hit_ratio_pct", "novel_strict_hit_ratio_pct"]


def compute_sim_map(pool_paths, chembl_fp_cache, workers):
    if chembl_fp_cache is None or not Path(chembl_fp_cache).is_file():
        return {}
    from stereolinkgpt_analysis.part2_benchmark.eval_novelty_diversity import (
        exact_max_tanimoto_parallel, smiles_to_packed_fp_batch,
    )

    hits = set()
    items = pool_paths.items() if isinstance(pool_paths, dict) else pool_paths
    for (_, target, _), path in items:
        cutoff = BENCHMARK5_ACTIVE_MEDIANS[target]
        for row in _load_scores(path):
            ds, qed, sa = (row.get(k) for k in ("docking_affinity", "qed", "sa_raw"))
            if None not in (ds, qed, sa) and ds < cutoff and qed > 0.5 and sa < 5.0 and row.get("smiles"):
                hits.add(row["smiles"])
    if not hits:
        return {}
    hit_list = sorted(hits)
    data = np.load(chembl_fp_cache)
    qp, qc = smiles_to_packed_fp_batch(hit_list)
    sims = exact_max_tanimoto_parallel(qp, qc, data["packed"], data["counts"], workers=workers)
    return {s: float(v) for s, v in zip(hit_list, sims)}


def paired_tests(df, arm, metric):
    if arm == FLAGSHIP:
        return 1.0, 1.0
    subset = df[df["arm"].isin([FLAGSHIP, arm])]
    pairs = subset.pivot(index=["target", "seed"], columns="arm", values=metric)
    pairs = pairs.reindex(columns=[FLAGSHIP, arm]).dropna()
    if len(pairs) < 2:
        return 1.0, 1.0
    a, b = pairs.to_numpy(dtype=float).T
    return float(ttest_rel(a, b).pvalue), float(wilcoxon(a, b, zero_method="wilcox").pvalue) if np.any(a != b) else 1.0


def _mean_sd(frame, keys, metrics, **extra):
    stats = {f"{m}_{suffix}": (m, op) for m in metrics for suffix, op in [("mean", "mean"), ("sd", "std")]}
    return frame.groupby(keys, as_index=False, sort=False).agg(**extra, **stats)


def aggregate_active_recovery(seed_dirs, out_dir):
    if not seed_dirs:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    global_metrics = ["total_gen_050_strict", "targets_hit_g50_strict", "total_gen_060", "targets_hit_g60",
                      "total_gen_060_strict", "targets_hit_g60_strict", "targets_hit_scaf_strict", "total_scaf_strict",
                      "targets_hit_t085", "mean_max_tanimoto", "peak_max_tanimoto"]
    target_metrics = ["analog_050_gen_strict", "analog_060_gen_all", "scaffold_gen_strict", "max_tanimoto_to_actives"]
    for scope, source, keys, metrics in [
        ("global", "global_all19", ["arm"], global_metrics), ("per_target", "per_target", ["arm", "target"], target_metrics),
    ]:
        df = pd.concat([pd.read_csv(Path(d) / f"active_recovery_{source}.csv") for d in seed_dirs], ignore_index=True)
        labels = df["arm"].map(MODEL_LABELS).fillna(df["arm"])
        df["model_label"] = df.get("model_label", labels).replace("TraceMol", "Pyxis").fillna(labels)
        extra = {"max_peak_tanimoto": ("peak_max_tanimoto", "max")} if scope == "global" else {}
        summary = _mean_sd(df, keys, metrics, model_label=("model_label", "first"), **extra)
        summary.to_csv(out_dir / f"active_recovery_3seed_{scope}_mean_sd.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--arms", nargs="*", default=ALL19_ARMS)
    parser.add_argument("--chembl-fp-cache", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--active-seed-dirs", type=Path, nargs="*", default=None)
    args = parser.parse_args()
    pools = {}
    for arm in args.arms:
        for target in BENCHMARK5_TARGETS:
            for seed in args.seeds:
                path = args.exp_root / "runs" / arm / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
                if path.is_file():
                    pools[arm, target, seed] = path
    sim_map = compute_sim_map(pools, args.chembl_fp_cache, args.workers)
    keys = ["arm", "model_label", "in_plan_a"]
    rows = []
    for (arm, target, seed), path in pools.items():
        result = evaluate_pool_benchmark5(path, arm, target, seed, sim_map=sim_map or None)
        rows.append({**result, "arm": arm, "model_label": MODEL_LABELS.get(arm, arm),
                     "in_plan_a": arm in PLAN_A_ARMS, "target": target, "seed": seed})
    per_pool = pd.DataFrame(rows, columns=[*keys, "target", "seed", *METRICS])
    per_target = _mean_sd(per_pool, [*keys, "target"], METRICS, n_seeds=("seed", "nunique"))
    per_seed = per_pool.groupby([*keys, "seed"], as_index=False, sort=False)[METRICS].mean()
    overall = _mean_sd(per_seed, keys, METRICS, n_seeds=("seed", "nunique"))
    for suffix, metric in [("strict", "strict_hit_ratio_pct"), ("top5_ds", "ds_top5pct_strict_qual")]:
        tests = [paired_tests(per_pool, arm, metric) for arm in overall["arm"]]
        overall[f"p_ttest_{suffix}"] = [t for t, w in tests]
        overall[f"p_wilcoxon_{suffix}"] = [w for t, w in tests]
    strict = "strict_hit_ratio_pct_mean"
    by_target = per_target.pivot(index="target", columns="arm", values=strict)
    wins = by_target.lt(by_target[FLAGSHIP], axis="index").sum() if FLAGSHIP in by_target else {}
    overall["targets_pyxis_beats_mean_strict"] = overall["arm"].map(wins)
    overall = overall.sort_values(strict, ascending=False, kind="stable")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in [("per_pool", per_pool), ("per_target_mean_sd", per_target),
                        ("per_seed_global", per_seed), ("global_mean_sd", overall)]:
        table.to_csv(args.out_dir / f"benchmark5_3seed_{name}.csv", index=False)
    aggregate_active_recovery(args.active_seed_dirs, args.out_dir)
    columns = ["model_label", "n_seeds", strict, "strict_hit_ratio_pct_sd", "ds_top5pct_strict_qual_mean", "p_wilcoxon_strict"]
    print(overall[columns].to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
