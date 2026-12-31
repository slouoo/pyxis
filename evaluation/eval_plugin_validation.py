"""Compare Benchmark5 leaf-gating arms by host, mode and actual docking-call budget."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from scipy.stats import wilcoxon

from pyxis.config import BENCHMARK5_ACTIVE_MEDIANS as ACTIVE_MEDIAN_DS
from pyxis.config import STRICT_QED_MIN, STRICT_SA_MAX
from evaluation.evaluate_benchmark5 import _load_scores, evaluate_pool_benchmark5
from evaluation.fig2_planA_metrics import scaffold
MODES = ("original", "coupled_penalty", "pyxis_plugin")

HOSTS = {"ChemTSv2": ("chemtsv2", "chemts_v2", "chemts"),
         "RationaleRL": ("rationalerl", "rationale_rl"), "Graph GA": ("graph_ga", "graphga")}
METRICS = {
    "strict_hit_ratio_pct": "Strict Hit %", "standard_hit_ratio_pct": "Standard Hit %",
    "strict_retention_pct": "Retention %", "ds_top5pct_strict_qual": "Top-5% Strict DS",
    "ds_mean": "Mean DS", "strict_scaffolds": "Strict Scaffolds", "qed_mean": "Mean QED",
    "sa_mean": "Mean SA", "mw_mean": "Mean MW", "traps_intercepted": "Traps Intercepted",
}


def compute_metrics(scores_jsonl: Path, target: str, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Use the paper's row filter, full-pool top-5% denominator, and Strict-hit scaffold definition."""
    median = ACTIVE_MEDIAN_DS[target]
    rows = _load_scores(scores_jsonl)
    paper = evaluate_pool_benchmark5(scores_jsonl, "", target, 0) if rows else {}
    out = {key: paper[key] if key in paper and math.isfinite(paper[key]) else None for key in METRICS}
    if not rows:
        out["strict_retention_pct"] = 0.0
    strict_scaffolds = {scaffold(r["smiles"]) for r in rows if float(r["docking_affinity"]) < median
                        and float(r["qed"]) > STRICT_QED_MIN and float(r["sa_raw"]) < STRICT_SA_MAX}
    out.update(pool_size=len(rows), active_median_ds=median, strict_scaffolds=len(strict_scaffolds - {"", None}),
               traps_intercepted=(summary or {}).get("plugin_telemetry", {}).get("traps_intercepted"))
    return out


def _host_mode(arm: str, summary: dict[str, Any]) -> tuple[str, str] | None:
    arm = arm.lower()
    declared = summary.get("plugin_host") or summary.get("host")
    names = [declared] if declared else [arm, summary.get("method", "")]
    host_ids = [str(name).lower().replace(" ", "_").replace("-", "_") for name in names]
    for host, aliases in HOSTS.items():
        if any(h == name or h.startswith(name + "_") for h in host_ids for name in aliases):
            mode = summary.get("plugin_mode") or next((m for m in MODES if arm.endswith("_" + m)), None)
            if mode is None and arm in aliases:
                mode = "original"
            if mode in MODES:
                return host, mode
    return None


def _comparison(pools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for pool in pools:
        grouped[pool["host"], pool["mode"], pool["docking_calls"]].append(pool)
    table = []
    for host in HOSTS:
        for mode in MODES:
            budgets = [calls for h, m, calls in grouped if (h, m) == (host, mode)]
            for calls in sorted(budgets or [None], key=lambda n: -1 if n is None else n):
                runs = grouped[host, mode, calls]
                targets = sorted({r["target"] for r in runs})
                result = dict(host=host, mode=mode, docking_calls=calls, runs=len(runs), targets=len(targets))
                seeds = sorted({r["seed"] for r in runs})
                result.update(seeds=seeds, n_seeds=len(seeds))
                for metric in METRICS:
                    seed_values = []
                    for seed in seeds:
                        values = [r[metric] for r in runs if r["seed"] == seed]
                        if metric == "traps_intercepted":
                            if None not in values:
                                seed_values.append(sum(values))
                        else:
                            valid = [v for v in values if v is not None]
                            if valid:
                                seed_values.append(fmean(valid))
                    mean, sd = _stats(seed_values)
                    if metric == "traps_intercepted":
                        counts = [r[metric] for r in runs]
                        result[metric] = sum(counts) if counts and None not in counts else None
                        result["traps_intercepted_per_seed_mean"] = mean if None not in counts else None
                        result["traps_intercepted_per_seed_sd"] = sd if None not in counts else None
                    else:
                        result[metric], result[metric + "_sd"] = mean, sd
                table.append(result)
    return table


def _stats(values):
    return (fmean(values) if values else None, stdev(values) if len(values) > 1 else None)


def _per_target(pools):
    groups = defaultdict(list)
    for r in pools:
        groups[r["host"], r["mode"], r["target"], r["docking_calls"]].append(r)
    rows = []
    for (host, mode, target, calls), runs in groups.items():
        row = dict(host=host, mode=mode, target=target, docking_calls=calls, n_seeds=len(runs))
        for metric in METRICS:
            values = [r[metric] for r in runs if r[metric] is not None]
            row[metric + "_mean"], row[metric + "_sd"] = _stats(values)
        rows.append(row)
    return rows


def _paired_tests(pools):
    groups = defaultdict(lambda: defaultdict(dict))
    for r in pools:
        groups[r["host"], r["docking_calls"]][r["mode"]][r["target"], r["seed"]] = r
    tests = []
    for (host, calls), modes in groups.items():
        for a, b in (("pyxis_plugin", "original"), ("pyxis_plugin", "coupled_penalty"),
                     ("coupled_penalty", "original")):
            pairs = sorted(modes[a].keys() & modes[b].keys())
            for metric in METRICS:
                if metric in ("mw_mean", "traps_intercepted"):
                    continue
                diffs = [modes[a][k][metric] - modes[b][k][metric] for k in pairs
                         if None not in (modes[a][k][metric], modes[b][k][metric])]
                p = None
                if diffs:
                    p = float(wilcoxon(diffs, alternative="two-sided").pvalue) if any(diffs) else 1.0
                tests.append(dict(host=host, docking_calls=calls, mode_a=a, mode_b=b,
                                  metric=metric, n=len(diffs), p_value=p))
    return tests


def _markdown(table: list[dict[str, Any]], budget: int | None, tests=()) -> str:
    scope = (f"Each run used {budget:,} docking calls." if budget is not None
             else "Runs with different reported call counts have separate rows.")
    lines = ["# Benchmark5 plug-in validation", "", scope, "",
             "Targets are averaged within each seed. Multi-seed results show mean ± sample SD. Calls/run includes docking failures. "
             "Hit rates use the paper's eligible scored pool. Traps Intercepted is the sum of reported batch "
             "events. A dash marks unavailable data."]
    for host in HOSTS:
        header = ["Mode", "Calls/run", "Runs", *METRICS.values()]
        lines.extend(["", f"## {host}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---", *["---:"] * (len(header) - 1)]) + " |"])
        for row in table:
            if row["host"] == host:
                values = [row["mode"], row["docking_calls"], row["runs"], *(row[k] for k in METRICS)]
                cells = ["—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v) for v in values]
                if row["n_seeds"] > 1:
                    for i, metric in enumerate(METRICS, 3):
                        if row[metric] is None:
                            continue
                        if metric == "traps_intercepted":
                            cells[i] += (f" ({row['traps_intercepted_per_seed_mean']:.3f} ± "
                                         f"{row['traps_intercepted_per_seed_sd']:.3f} per seed)")
                        else:
                            sd = row[metric + "_sd"]
                            cells[i] += f" ± {sd:.3f}" if sd is not None else " ± —"
                lines.append("| " + " | ".join(cells) + " |")
    if tests:
        lines.extend(["", "## Paired two-sided Wilcoxon p-values", ""])
        groups = defaultdict(list)
        for t in tests:
            if t["n"]:
                key = (t["host"], t["docking_calls"], t["mode_a"], t["mode_b"])
                groups[key].append(f"{METRICS[t['metric']]} {t['p_value']:.3g} (n={t['n']})")
        for (host, calls, a, b), results in groups.items():
            lines.append(f"- {host}, {calls} calls, {a} vs {b}: " + ", ".join(results))
    return "\n".join(lines) + "\n"


def evaluate(output_root: Path, budget: int | None = None, seeds: list[int] | None = None,
             out_prefix: str = "plugin_validation_summary") -> dict[str, Any]:
    pools = []
    seen = set()
    for path in sorted((output_root / "runs").glob("*/*/seed*/evaluation/summary.json")):
        arm, target, seed_dir = path.relative_to(output_root / "runs").parts[:3]
        if target not in ACTIVE_MEDIAN_DS:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        identity = _host_mode(arm, summary)
        if identity is None or summary.get("status", "completed") != "completed":
            continue
        calls = summary.get("stats", {}).get("docking_calls", summary.get("docking_calls"))
        if budget is not None and budget != calls:
            continue
        seed = int(seed_dir.removeprefix("seed"))
        if seeds is not None and seed not in seeds:
            continue
        key = (*identity, target, seed, calls)
        if key in seen:
            raise ValueError(f"Multiple completed arms for the same host, mode, target, seed and budget: {key}")
        seen.add(key)
        metrics = compute_metrics(path.with_name("scores.jsonl"), target, summary)
        pools.append(dict(arm=arm, host=identity[0], mode=identity[1], target=target, seed=seed,
                          docking_calls=calls, **metrics))
    if not pools:
        raise ValueError(f"No matching completed plug-in validation runs under {output_root / 'runs'}")
    table = _comparison(pools)
    included = sorted({r["seed"] for r in pools})
    tests = _paired_tests(pools)
    report = {"docking_call_budget": budget, "per_run": pools, "comparison": table,
              "seeds": included, "n_seeds": len(included), "per_target": _per_target(pools), "wilcoxon": tests}
    markdown = _markdown(table, budget, tests)
    (output_root / f"{out_prefix}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output_root / f"{out_prefix}.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=3000,
                        help="Required actual docking calls per completed run (default 3000)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--out-prefix", default="plugin_validation_summary")
    args = parser.parse_args()
    evaluate(args.output_root, args.budget, args.seeds, args.out_prefix)


if __name__ == "__main__":
    main()
