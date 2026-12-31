"""Evaluate Pyxis ablations from runs/<arm>/<target>/seed<N>/evaluation."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyxis import config
from evaluation.ablation_causal_stats import HITS, KS
from evaluation.fig2_planA_metrics import scaffold
from functools import lru_cache
from operator import attrgetter
from typing import NamedTuple
from rdkit import Chem
from rdkit.Chem import Descriptors
import warnings

FULL = "part1_v23_feasible_gated"

BASE = "part1_v21_compact_mw"

NO_EPS = "ablation_no_epsilon"

COUPLED = "part1_v22_pareto_compact_div"

NO_COMPACT = "part1_delayed_surrogate"

NO_PARETO = "ablation_no_pareto"

NO_REFRESH = "ablation_static_prefix"

NO_LORA = "ablation_no_lora"

V1 = "baseline_v1"

ARMS = {
    FULL: "Pyxis (Full, v2.3)",
    BASE: "w/o Gate (v2.1 Base)",
    NO_EPS: "w/o ε-Exploration",
    COUPLED: "Coupled Penalty (v2.2)*",
    NO_COMPACT: "w/o Compact-MW",
    NO_PARETO: "w/o Pareto (DS-only)",
    NO_REFRESH: "w/o Dynamic Refresh",
    NO_LORA: "w/o Target LoRA",
    V1: "v1 Baseline",
}

DS_FIELDS = ("ds", "docking_score", "docking_affinity", "dock_score", "vina_score", "affinity", "docking")

SA_FIELDS = ("sa_raw", "sa", "sa_score", "sascore")

QED_MIN = 0.7

SA_MAX = 3.0

def jsonl_records(path):
    with open(path, encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                warnings.warn(f"Skipping malformed JSON at {path}:{line_no}: {exc.msg}", stacklevel=2)
                continue
            if isinstance(record, dict):
                yield record

def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None

def score_number(record, keys):
    for key in keys:
        number = finite_number(record.get(key))
        if number is not None:
            return number
    return None

@lru_cache(maxsize=None)
def molecular_weight(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and mol.GetNumAtoms():
            return finite_number(Descriptors.MolWt(mol))
    except (ValueError, RuntimeError, OverflowError):
        pass
    return None

class Candidate(NamedTuple):
    canonical: str | None
    smiles: str | None
    qed: float
    sa: float
    ds: float

def valid_predictions(predictions):
    result = []
    if not isinstance(predictions, list):
        return result
    for pred in predictions:
        if not isinstance(pred, dict):
            continue
        qed = finite_number(pred.get("qed"))
        sa = finite_number(pred.get("sa_raw"))
        ds = finite_number(pred.get("predicted_docking_affinity"))
        if qed is None or sa is None or ds is None:
            continue
        canonical = pred.get("canonical")
        if not isinstance(canonical, str) or not canonical.strip():
            canonical = None
        smiles = pred.get("smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            smiles = canonical
        result.append(Candidate(canonical, smiles, qed, sa, ds))
    return result

def gate_pick(preds):
    """Select the lowest predicted DS within the first available tier."""
    tier1 = [p for p in preds if p.qed > QED_MIN and p.sa < SA_MAX]
    if tier1:
        return min(tier1, key=attrgetter("ds")), 1
    tier2 = [p for p in preds if p.qed > 0.5 and p.sa < 5.0]
    if tier2:
        return min(tier2, key=attrgetter("ds")), 2
    return min(preds, key=attrgetter("ds")), 3

def candidate_weight(candidate):
    weight = molecular_weight(candidate.smiles) if candidate.smiles else None
    if weight is None and candidate.canonical and candidate.canonical != candidate.smiles:
        weight = molecular_weight(candidate.canonical)
    return weight

def regression_summary(pairs):
    """Intercept-inclusive OLS on every measurable pair; null denotes an undefined statistic."""
    result = {"n": len(pairs), "slope": None, "intercept": None, "r2": None, "pairs": pairs}
    if len(pairs) < 2:
        return result
    x, y = np.asarray(pairs, dtype=float).T
    xc, yc = x - x.mean(), y - y.mean()
    ssx = float(xc @ xc)
    if np.ptp(x) == 0 or ssx == 0:
        return result
    slope = float((xc @ yc) / ssx)
    result.update(slope=slope, intercept=float(y.mean() - slope * x.mean()))
    ssy = float(yc @ yc)
    if np.ptp(y) != 0 and ssy > 0:
        residual = yc - slope * xc
        result["r2"] = float(1.0 - (residual @ residual) / ssy)
    return result

SOURCE_ARM_LABELS = ARMS

TARGETS = config.BENCHMARK5_TARGETS
ARM_LABELS = {("ablation_v23_no_lora" if arm == NO_LORA else arm): label
              for arm, label in SOURCE_ARM_LABELS.items()}
ARMS = list(ARM_LABELS)
BUDGET = 3000
FULL, BASE, _, COUPLED = ARMS[:4]
CHUNKS = ("chunk_strict_pct", "chunk_mw", "chunk_qed", "chunk_sa")
CURVE = "cumulative_strict_hits"


def scored_values(row):
    ds = score_number(row, DS_FIELDS)
    qed = finite_number(row.get("qed"))
    sa = score_number(row, SA_FIELDS)
    if (ds is not None and -30 <= ds <= 50 and qed is not None and 0 <= qed <= 1.001
            and sa is not None and 0 <= sa <= 10.5):
        return ds, qed, sa


def pool_metrics(path, target):
    rows, outcomes = [], {}
    scaffolds = set()
    median = config.BENCHMARK5_ACTIVE_MEDIANS[target]
    for row in jsonl_records(path):
        smi = row.get("smiles")
        if row.get("status") != "ok" or not isinstance(smi, str) or smi in outcomes:
            continue
        values = scored_values(row)
        if values is None:
            continue
        mw = molecular_weight(smi)
        if mw is None:
            continue
        ds, qed, sa = values
        hit = ds < median and qed > config.STRICT_QED_MIN and sa < config.STRICT_SA_MAX
        outcomes[smi] = hit
        if hit:
            core = scaffold(smi)
            if core:
                scaffolds.add(core)
        rows.append((*values, mw))
        if len(rows) == BUDGET:
            break
    minimum = math.ceil(BUDGET * 2950 / 3000)
    if not minimum <= len(rows) <= BUDGET:
        raise ValueError(f"{path}: found {len(rows)} unique valid scored molecules, need {minimum} to {BUDGET}")
    ds, qed, sa, mw = np.asarray(rows).T
    aff = ds < median
    feasible = (qed > config.STRICT_QED_MIN) & (sa < config.STRICT_SA_MAX)
    standard = aff & (qed > config.STANDARD_QED_MIN) & (sa < config.STANDARD_SA_MAX)
    hits = feasible & aff
    calls = np.flatnonzero(hits) + 1
    qualified = np.sort(ds[feasible])
    limit = math.ceil(0.05 * len(rows))
    top = qualified[:limit]
    metrics = dict(strict_hit_ratio_pct=100 * hits.mean(), standard_hit_ratio_pct=100 * standard.mean(),
                   strict_retention_pct=100 * len(calls) / max(1, standard.sum()), ds_mean=ds.mean(),
                   ds_top5pct_strict_qual=top.mean() if top.size else None, strict_scaffolds=len(scaffolds),
                   affinity_hit_pct=100 * aff.mean(), strict_feas_pct=100 * feasible.mean(),
                   cum_strict_hits=len(calls), mw_mean=mw.mean(), qed_mean=qed.mean(), sa_mean=sa.mean())
    metrics.update({f"ob_{n}": int(calls[n-1]) if len(calls) >= n else BUDGET for n in HITS})
    for key, values in zip(CHUNKS, (100 * hits, mw, qed, sa)):
        metrics[key] = [float(chunk.mean()) for chunk in np.array_split(values, 10)]
    metrics[CURVE] = np.searchsorted(calls, range(0, BUDGET + 1, 100), side="right").tolist()
    return metrics, outcomes


def read_proposals(paths, outcomes, target, totals, tiers, pairs):
    """Count selection-event shares and strict hits among measured selections of each tier."""
    leaves = 0
    for path in paths:
        pending = {}
        for event in jsonl_records(path):
            batch = event.get("batch_id")
            if event.get("event") == "score_return" and batch in pending:
                tier, fallback = pending.pop(batch)
                row = event.get("record") or {}
                values = scored_values(row) if row.get("status") == "ok" else None
                if values:
                    ds, qed, sa = values
                    fallback = (ds < config.BENCHMARK5_ACTIVE_MEDIANS[target]
                                and qed > config.STRICT_QED_MIN and sa < config.STRICT_SA_MAX)
                if fallback is not None:
                    tiers[tier-1, 1:] += (1, fallback)
            if event.get("event") != "selection":
                continue
            rows = event.get("predictions") or event.get("proposals") or event.get("candidates")
            preds = valid_predictions(rows)
            # Older proposals/candidates ledgers counted only comparative selections.
            if not preds or (not event.get("predictions") and len(preds) < 2):
                continue
            leaves += 1
            for i, k in enumerate(KS):
                chosen, tier = gate_pick(preds[:k])
                totals[i] += (tier == 1, chosen.qed, chosen.ds)
            chosen, tier = gate_pick(preds)
            raw = min(preds, key=lambda p: p.ds)
            if tier == 1 and raw.canonical and chosen.canonical and raw.canonical != chosen.canonical:
                pairs["qed"].append((raw.qed, chosen.qed - raw.qed))
                a, b = candidate_weight(raw), candidate_weight(chosen)
                if a is not None and b is not None:
                    pairs["mw"].append((a, b-a))
            index = event.get("selected_index")
            if index is not None:
                if not isinstance(index, int) or not 0 <= index < len(rows):
                    continue
                actual = valid_predictions(rows[index:index+1])
                if not actual:
                    continue
                chosen, tier = gate_pick(actual)
            tiers[tier-1, 0] += 1
            hit = outcomes.get(chosen.canonical, outcomes.get(chosen.smiles))
            if batch is not None:
                pending[batch] = tier, hit
            elif hit is not None:
                tiers[tier-1, 1:] += (1, hit)
        for tier, hit in pending.values():
            if hit is not None:
                tiers[tier-1, 1:] += (1, hit)
    return leaves


def tier_summary(counts):
    result = {}
    total = counts[:, 0].sum()
    for i, (selected, measured, strict) in enumerate(counts, 1):
        result.update({f"t{i}_n": int(selected), f"t{i}_measured": int(measured),
                       f"t{i}_pct": 100 * selected / total if total else None,
                       f"t{i}_strict_pct": 100 * strict / measured if measured else None})
    return result


def reduce_metrics(rows, sd=False):
    result = {}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows], dtype=float)
        stat = values.std(axis=0, ddof=1) if sd else values.mean(axis=0)
        result[key] = np.where(np.isfinite(stat), stat, None).tolist()
    return result


def evaluate(roots, seeds):
    if len(set(seeds)) != 3 or len(seeds) != 3:
        raise ValueError("Provide three distinct seeds.")
    pools, means, sds, targets, target_sds = {}, {}, {}, {}, {}
    pairs = {"qed": [], "mw": []}
    tiers = {t: np.zeros((3, 3), dtype=int) for t in TARGETS}
    leaves = {s: {} for s in seeds}
    sweep = np.zeros((len(KS), 3))
    seed_sweeps = []
    for arm in ARMS:
        pool = pools[arm] = {}
        seed_means = []
        for seed in seeds:
            pool[seed] = {}
            target_sweeps = []
            for target in TARGETS:
                rel = Path(arm, target, f"seed{seed}", "evaluation", "scores.jsonl")
                path = next((r / rel for r in roots if (r / rel).is_file()), None)
                if path is None:
                    raise FileNotFoundError(f"Missing {rel} under {roots}")
                pool[seed][target], outcomes = pool_metrics(path, target)
                if arm == FULL:
                    paths = sorted((path.parent / "proposals").glob("*.jsonl"))
                    totals = np.zeros_like(sweep)
                    count = read_proposals(paths, outcomes, target, totals, tiers[target], pairs)
                    leaves[seed][target] = count
                    if count:
                        target_sweeps.append(totals / count)
                    sweep += totals
            seed_means.append(reduce_metrics(list(pool[seed].values())))
            if arm == FULL and target_sweeps:
                seed_sweeps.append(np.mean(target_sweeps, axis=0))
        means[arm], sds[arm] = reduce_metrics(seed_means), reduce_metrics(seed_means, sd=True)
        by_target = {t: [pool[s][t] for s in seeds] for t in TARGETS}
        targets[arm] = {t: reduce_metrics(rows) for t, rows in by_target.items()}
        target_sds[arm] = {t: reduce_metrics(rows, sd=True) for t, rows in by_target.items()}

    per_target_hits = lambda data: {a: {t: row["strict_hit_ratio_pct"] for t, row in ts.items()}
                                    for a, ts in data.items()}
    data = dict(seeds=seeds, n_seeds=len(seeds), targets=TARGETS, arm_order=ARMS, arm_labels=ARM_LABELS, per_pool=pools,
                five_target_means=means, five_target_sds=sds, per_target_means=targets,
                per_target_sds=target_sds, calls=list(range(0, BUDGET + 1, 100)),
                per_target_strict_hit=per_target_hits(targets),
                per_target_strict_hit_ratio_pct=per_target_hits(targets),
                per_target_strict_hit_ratio_pct_sd=per_target_hits(target_sds),
                tier_breakdown={t: tier_summary(v) for t, v in tiers.items()},
                selection_leaves_per_seed_target=leaves,
                trap_interception={k: regression_summary(v) for k, v in pairs.items()})
    for key, records in pairs.items():
        data["trap_interception"]["raw_" + key] = [raw for raw, delta in records]
        data["trap_interception"]["sel_" + key] = [raw + delta for raw, delta in records]
    data["tier_breakdown"]["global"] = tier_summary(sum(tiers.values()))
    data["trap_interception"]["n_intercepted_leaves"] = len(pairs["qed"])
    data["affinity_feasibility_decomp"] = {
        a: dict(aff_pct=m["affinity_hit_pct"], feas_pct=m["strict_feas_pct"], strict_pct=m["strict_hit_ratio_pct"])
        for a, m in means.items()}
    for suffix, global_rows, target_rows in [("", means, targets), ("_sd", sds, target_sds)]:
        for field in CHUNKS:
            data[field+suffix] = {a: row[field] for a, row in global_rows.items()}
        data["strict_hit_scaffolds"+suffix] = {a: row["strict_scaffolds"] for a, row in global_rows.items()}
        data["per_target_cumulative"+suffix] = {t: {a: target_rows[a][t][CURVE] for a in ARMS} for t in TARGETS}
    data[CURVE] = {"calls": data["calls"], "curves": {a: means[a][CURVE] for a in ARMS},
                   "curves_sd": {a: sds[a][CURVE] for a in ARMS}}
    count = sum(sum(ts.values()) for ts in leaves.values())
    data["selection_leaves"] = count
    data["k_sweep"] = {}
    for i, k in enumerate(KS):
        entry = {"tier1_leaves": int(sweep[i, 0])}
        for j, (key, scale) in enumerate([("tier1_capture_pct", 100), ("mean_qed", 1), ("mean_pred_ds", 1)]):
            entry[key+"_pooled"] = scale * sweep[i, j] / count if count else None
            entry[key] = scale * np.mean([s[i, j] for s in seed_sweeps]) if seed_sweeps else None
            entry[key+"_sd"] = (np.std([s[i,j] * scale for s in seed_sweeps], ddof=1)
                                if len(seed_sweeps) > 1 else None)
        data["k_sweep"][str(k)] = entry
    return data


def write_results(data, out, out_json):
    from scipy.stats import wilcoxon

    out.mkdir(parents=True, exist_ok=True)
    metrics = [key for key in data["five_target_means"][FULL] if key not in (*CHUNKS, CURVE)]
    summary, targets, tests = [], [], []
    for arm in ARMS:
        for target in [None, *TARGETS]:
            if target is None:
                row, sd = data["five_target_means"][arm], data["five_target_sds"][arm]
                record = {"arm": arm}
                summary.append(record)
            else:
                row, sd = data["per_target_means"][arm][target], data["per_target_sds"][arm][target]
                record = {"arm": arm, "target": target}
                targets.append(record)
            for key in metrics:
                record[key+"_mean"], record[key+"_sd"] = row[key], sd[key]
    pools = data["per_pool"]
    for ref, arm in [(FULL, a) for a in ARMS[1:]] + [(COUPLED, BASE)]:
        for key in metrics:
            pairs = [(pools[ref][s][t][key], pools[arm][s][t][key]) for s in data["seeds"] for t in TARGETS]
            diff = np.array([a-b for a,b in pairs if a is not None and b is not None])
            p = None
            if len(diff) == len(pairs):
                p = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff) else 1.0
            tests.append(dict(reference=ref, arm=arm, metric=key, n=len(diff), p_value=p))
    data["wilcoxon"] = tests
    for row in (r for arm in pools.values() for seed in arm.values() for r in seed.values()):
        row["ob"] = {str(n): row[f"ob_{n}"] for n in HITS}
    for name, rows in [("summary", summary), ("per_target", targets), ("wilcoxon", tests)]:
        with (out / f"ablation_3seed_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--extra-runs-dir", type=Path, help="Preferred root for additional seed runs")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out-json", type=Path, help="Defaults to OUT_DIR/ablation_3seed_metrics.json")
    parser.add_argument("--seeds", type=int, nargs=3, default=[42, 43, 44])
    args = parser.parse_args()
    roots = [r for r in (args.extra_runs_dir, args.runs_dir) if r is not None]
    write_results(evaluate(roots, args.seeds), args.out_dir,
                  args.out_json or args.out_dir / "ablation_3seed_metrics.json")


if __name__ == "__main__":
    main()
