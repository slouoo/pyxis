"""Summarize seed 42 runs. Oracle burden counts evaluations through the Nth strict hit."""
import argparse
import json
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
MED = {"parp1": -10.0, "fa7": -8.5, "5ht1b": -8.7845, "braf": -10.3, "jak2": -9.1}
ARMS = ["part1_v23_feasible_gated", "part1_v21_compact_mw", "ablation_no_epsilon",
        "part1_v22_pareto_compact_div", "part1_delayed_surrogate", "ablation_no_pareto",
        "ablation_static_prefix", "ablation_no_lora", "baseline_v1"]
METRICS = ["strict_hit_ratio_pct", "standard_hit_ratio_pct", "strict_retention_pct", "ds_mean",
           "ds_top5pct_strict_qual", "mw_mean", "qed_mean", "sa_mean"]
BRAF_ARMS = {"part1_v23_feasible_gated", "ablation_no_pareto", "part1_v22_pareto_compact_div"}
HITS, KS = [10, 50, 100, 200], [1, 2, 4, 6, 8, 10, 12]
Proposal = namedtuple("Proposal", "qed sa ds canonical")


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


@lru_cache(maxsize=None)
def molwt(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Descriptors.MolWt(mol) if mol is not None else np.nan


def number(row, *keys):
    try:
        value = float(next((row[k] for k in keys if row.get(k) is not None), np.nan))
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def score_frame(path, target):
    seen, rows = set(), []
    for row in jsonl(path):
        smiles = row.get("smiles")
        if row.get("status") != "ok" or not smiles or smiles in seen:
            continue
        seen.add(smiles)
        ds = number(row, "ds", "docking_score", "docking_affinity", "dock_score", "vina_score")
        qed, sa = number(row, "qed"), number(row, "sa_raw", "sa", "sa_score")
        rows.append((qed, ds, molwt(smiles), ds < MED[target] and qed > 0.7 and sa < 3.0))
        if len(rows) == 3000:
            break
    return pd.DataFrame(rows, columns=["qed", "ds", "mw", "strict"], dtype=float)


def arm_metrics(runs, arm, table, traversal):
    per_target = table.loc[arm].loc[TARGETS]
    burdens, chunks = [], []
    for target in TARGETS:
        frame = score_frame(runs / arm / target / "seed42/evaluation/scores.jsonl", target)
        hit = np.flatnonzero(frame["strict"]) + 1
        burdens.append([hit[n - 1] if len(hit) >= n else 3000 for n in HITS])
        chunk = np.arange(len(frame)) // 300
        chunks.append(frame[["strict", "mw"]].groupby(chunk).mean().reindex(range(10)))
        if target == "braf" and arm in BRAF_ARMS:
            for key in ("qed", "ds"):
                traversal[f"{arm}_{key}"] = frame[key].to_numpy()
            traversal[f"{arm}_chunk"] = chunk
    means = pd.concat(chunks).groupby(level=0).mean()
    return {**per_target.mean().to_dict(), "per_target_strict_hit_ratio_pct": per_target["strict_hit_ratio_pct"].to_dict(),
            "ob": dict(zip(HITS, np.mean(burdens, axis=0))), "chunk_strict_pct": (100 * means["strict"]).tolist(),
            "chunk_mw": means["mw"].tolist()}


def selections(runs):
    for target in TARGETS:
        folder = runs / ARMS[0] / target / "seed42/evaluation/proposals"
        for path in sorted(folder.glob("*.jsonl")):
            for event in jsonl(path):
                if event.get("event") != "selection":
                    continue
                valid = []
                for row in event.get("proposals") or event.get("candidates") or []:
                    if isinstance(row, dict):
                        values = [number(row, k) for k in ("qed", "sa_raw", "predicted_docking_affinity")]
                        if np.isfinite(values).all():
                            valid.append(Proposal(*values, row.get("canonical")))
                if len(valid) >= 2:
                    yield valid


def choose(sub):
    tier1 = [p for p in sub if p.qed > 0.7 and p.sa < 3.0]
    pool = tier1 or [p for p in sub if p.qed > 0.5 and p.sa < 5.0] or sub
    return min(pool, key=lambda p: p.ds), bool(tier1)


def proposal_metrics(runs):
    totals, traps, count = np.zeros((len(KS), 3)), [], 0
    for candidates in selections(runs):
        count += 1
        for i, k in enumerate(KS):
            best, captured = choose(candidates[:k])
            totals[i] += (100 * captured, best.qed, best.ds)
        best, captured = choose(candidates)
        raw = min(candidates, key=lambda p: p.ds)
        if captured and raw.canonical and best.canonical and raw.canonical != best.canonical:
            raw_mw = molwt(raw.canonical)
            traps.append((raw.qed, best.qed - raw.qed, raw_mw, molwt(best.canonical) - raw_mw, best.ds - raw.ds))
    names = ["tier1_capture_pct", "mean_qed", "mean_pred_ds"]
    sweep = pd.DataFrame(totals / (count or np.nan), index=KS, columns=names).to_dict("index")
    return sweep, pd.DataFrame(traps, columns=["raw_qed", "dqed", "raw_mw", "dmw", "dds"], dtype=float)


def ols(frame, x, y):
    pairs = frame[[x, y]].dropna()
    slope = pairs[x].cov(pairs[y]) / pairs[x].var() if pairs[x].nunique() > 1 else None
    r2 = pairs[x].corr(pairs[y]) ** 2 if slope is not None and pairs[y].nunique() > 1 else None
    return {"slope": slope, "r2": r2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--runs-dir", "--per-target-csv", "--out-dir"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    csv = pd.read_csv(args.per_target_csv)
    table = csv[csv["seed"].eq(42) & csv["arm"].isin(ARMS)].groupby(["arm", "target"])[METRICS].mean()
    traversal = {}
    arms = {arm: arm_metrics(args.runs_dir, arm, table, traversal) for arm in ARMS}
    sweep, traps = proposal_metrics(args.runs_dir)
    fits = {f"{y}_on_{x}": ols(traps, x, y) for x, y in [("raw_qed", "dqed"), ("raw_mw", "dmw")]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "braf_traversal.npz", **traversal)
    np.savez_compressed(args.out_dir / "trap_interception.npz", **dict(traps.items()))
    metrics = pd.Series({"arms": arms, "k_sweep": sweep, "trap_ols": fits})
    metrics.to_json(args.out_dir / "ablation_causal_metrics.json", indent=2, double_precision=15)
    print("SAVED_OK")


if __name__ == "__main__":
    main()
