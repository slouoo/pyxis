"""Recompute Fig. 4, Fig. S3, and Table S5 datasets after unique-molecule deduplication.

Reads raw seed-42 five-target logs (cache.sqlite + proposals/*.jsonl) for
part1_v23_feasible_gated, deduplicates non-terminal leaf decisions by
(target, canonical_smiles) keeping the first chronological visit, verifies zero
cross-fold molecule overlap under 5-fold GroupKFold(target:tree_id), and exports
new versioned files without modifying any legacy archive.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils import resample

RDLogger.DisableLog("rdApp.*")

TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
ACTIVE_MEDIANS = {
    "parp1": -10.00,
    "fa7": -8.50,
    "5ht1b": -8.7845,
    "braf": -10.30,
    "jak2": -9.10,
}
STANDARD_QED_MIN = 0.50
STANDARD_SA_MAX = 5.00
STRICT_QED_MIN = 0.70
STRICT_SA_MAX = 3.00

SEL_FEATURES = [
    "is_tier1", "is_tier2", "pred_ds_rank_in_tier", "pred_ds_margin_vs_sib_med",
    "qed_margin_vs_sib_med", "sa_margin_vs_sib_med", "predicted_docking_affinity",
    "predicted_p_top5", "predicted_std_ds", "qed", "sa_raw", "mw", "n_tier1_in_batch",
    "cur_step", "penalty_scale",
]
OUTCOME_FEATURES = [
    "predicted_docking_affinity", "predicted_quantile_ds", "predicted_p_top5", "predicted_std_ds",
    "pred_ds_margin_vs_sib_med", "qed", "sa_raw", "mw", "logp", "tpsa", "hbd", "hba",
    "rotatable_bonds", "aromatic_rings", "fsp3", "chiral_centers", "is_tier1",
    "n_tier1_in_batch", "cur_step", "node_depth", "prefix_heavy_atoms", "penalty_scale",
    "search_epoch", "n_fragments", "is_exploitation",
]
COND_FEATURES = [f for f in OUTCOME_FEATURES if f != "is_tier1"]
COND_FEATURES_WITH_NORM_DS = [*COND_FEATURES, "pred_ds_minus_median"]

_DESC_FUNCS = {
    "mw": Descriptors.MolWt,
    "heavy_atoms": rdMolDescriptors.CalcNumHeavyAtoms,
    "logp": Descriptors.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "hbd": Lipinski.NumHDonors,
    "hba": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds,
    "aromatic_rings": Lipinski.NumAromaticRings,
    "fsp3": rdMolDescriptors.CalcFractionCSP3,
    "chiral_centers": lambda mol: len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
}


@lru_cache(maxsize=131072)
def _canon_smiles(smi: str) -> str:
    if not isinstance(smi, str) or not smi.strip():
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or not mol.GetNumAtoms():
        return smi.strip()
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=131072)
def _mol_descs(smi: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
    if mol is None or not mol.GetNumAtoms():
        return dict.fromkeys(_DESC_FUNCS, math.nan)
    return {k: float(fn(mol)) for k, fn in _DESC_FUNCS.items()}


def _parse_n_frags(sentence: str | None) -> float:
    if not isinstance(sentence, str) or not sentence.strip():
        return math.nan
    tokens = "".join(sentence.split()).replace("[BOS]", "").replace("[EOS]", "")
    return float(len([f for f in tokens.split("[SEP]") if f]))


def _f(v: Any) -> float:
    try:
        return float(v) if v is not None else math.nan
    except (TypeError, ValueError):
        return math.nan


def load_target_raw(eval_dir: Path, target: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    cutoff = ACTIVE_MEDIANS[target]
    scores_by_key: dict[str, dict[str, Any]] = {}
    traces_by_event: dict[tuple[int, int, str], dict[str, Any]] = {}

    db_path = eval_dir / "cache.sqlite"
    if db_path.is_file():
        uri = db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for key, index, record, payload in db.execute(
                "SELECT s.key, s.success_index, s.record, t.trace_json FROM scores s "
                "LEFT JOIN successful_traces t ON s.key=t.key WHERE s.valid=1 AND s.success_index IS NOT NULL"
            ):
                scores_by_key[key] = dict(json.loads(record), success_index=index)
                if payload is not None:
                    raw = json.loads(payload)
                    traces_by_event[raw.get("tree_id"), raw.get("batch_id"), raw.get("node_id")] = {
                        "key": key, "success_index": index, "sentence": raw.get("sentence")
                    }
    else:
        scores_jsonl = eval_dir / "scores.jsonl"
        if scores_jsonl.is_file():
            with scores_jsonl.open(encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    smi = r.get("smiles") or r.get("canonical") or r.get("key")
                    if isinstance(smi, str) and smi:
                        scores_by_key.setdefault(smi, dict(r, success_index=r.get("success_index", idx + 1)))
        trees_dir = eval_dir / "trees"
        if trees_dir.is_dir():
            for tp in trees_dir.glob("*.json"):
                try:
                    tdata = json.loads(tp.read_text(encoding="utf-8"))
                    if isinstance(tdata, dict):
                        for ev in tdata.get("traces", []) or []:
                            if isinstance(ev, dict):
                                traces_by_event[ev.get("tree_id"), ev.get("batch_id"), ev.get("node_id")] = ev
                except Exception:
                    pass

    # Count total strict hits in cache.sqlite for seed-42 Table S1 cross-check
    cache_strict = 0
    for rec in scores_by_key.values():
        ds, qed, sa = _f(rec.get("docking_affinity")), _f(rec.get("qed")), _f(rec.get("sa_raw"))
        if rec.get("status", "ok") == "ok" and math.isfinite(ds) and ds < cutoff and qed > STRICT_QED_MIN and sa < STRICT_SA_MAX:
            cache_strict += 1

    proposal_rows = []
    decision_rows = []
    # Chronological tree_id order
    prop_files = sorted((eval_dir / "proposals").glob("*.jsonl"), key=lambda p: int(p.stem))
    visit_seq = 0
    for ppath in prop_files:
        tree_id = int(ppath.stem)
        sels: dict[tuple[int, int, str], dict[str, Any]] = {}
        rets: dict[tuple[int, int, str], dict[str, Any]] = {}
        sel_order: list[tuple[int, int, str]] = []
        with ppath.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("event") == "selection":
                    k = (tree_id, ev["batch_id"], ev["node_id"])
                    if k not in sels:
                        sel_order.append(k)
                    sels[k] = ev
                elif ev.get("event") == "score_return" and ev.get("batch_id") is not None:
                    rets.setdefault((tree_id, ev["batch_id"], ev["node_id"]), ev)

        for key in sel_order:
            sel = sels[key]
            preds = sel["predictions"]
            chosen_idx = sel["selected_index"]
            valid = {
                i: p for i, p in enumerate(preds)
                if p.get("status") == "ok" and p.get("predicted_docking_affinity") is not None
            }
            strict = {i for i, p in valid.items() if p["qed"] > STRICT_QED_MIN and p["sa_raw"] < STRICT_SA_MAX}
            standard = {i for i, p in valid.items() if p["qed"] > STANDARD_QED_MIN and p["sa_raw"] < STANDARD_SA_MAX}
            tiers = {i: 1 if i in strict else 2 if i in standard else 3 for i in valid}
            active_tier = min(tiers.values(), default=3)
            values = {i: [p["predicted_docking_affinity"], p["qed"], p["sa_raw"]] for i, p in valid.items()}
            depth = str(key[2]).count("-")

            for i, pred in enumerate(preds):
                chosen = (i == chosen_idx)
                if i not in valid and not chosen:
                    continue
                siblings = [v for j, v in values.items() if j != i]
                if i in valid and siblings:
                    margins = (np.median(siblings, axis=0) - np.array(values[i], dtype=float)) * np.array([1.0, -1.0, 1.0])
                else:
                    margins = (math.nan, math.nan, math.nan)
                rank = (1 + sum(values[j][0] < values[i][0] for j in valid if tiers[j] == tiers[i])) if i in valid else math.nan
                smiles = pred.get("smiles") or pred.get("canonical") or ""
                canon = _canon_smiles(smiles)
                descs = _mol_descs(smiles)
                pred_ds = _f(pred.get("predicted_docking_affinity"))
                base_row = {
                    "target": target,
                    "tree_id": tree_id,
                    "batch_id": key[1],
                    "node_id": key[2],
                    "node_depth": depth,
                    "cur_step": sel.get("cur_step"),
                    "prefix_heavy_atoms": sel.get("prefix_heavy_atoms"),
                    "penalty_scale": sel.get("penalty_scale"),
                    "branch": sel.get("branch"),
                    "is_exploitation": float(sel.get("branch") == "exploitation"),
                    "cand_idx": i,
                    "is_selected": bool(chosen),
                    "is_tier1": float(i in strict),
                    "is_tier2": float(i in standard),
                    "active_tier": active_tier,
                    "n_tier1_in_batch": float(len(strict)),
                    "n_valid_in_batch": float(len(valid)),
                    "predicted_docking_affinity": pred_ds,
                    "pred_ds_minus_median": (pred_ds - cutoff) if math.isfinite(pred_ds) else math.nan,
                    "predicted_mean_ds": _f(pred.get("predicted_mean_ds")),
                    "predicted_quantile_ds": _f(pred.get("predicted_quantile_ds")),
                    "predicted_std_ds": _f(pred.get("predicted_std_ds")),
                    "predicted_p_top5": _f(pred.get("predicted_p_top5")),
                    "qed": _f(pred.get("qed")),
                    "sa_raw": _f(pred.get("sa_raw")),
                    "smiles": smiles,
                    "canonical_smiles": canon,
                    "pred_ds_margin_vs_sib_med": float(margins[0]),
                    "qed_margin_vs_sib_med": float(margins[1]),
                    "sa_margin_vs_sib_med": float(margins[2]),
                    "pred_ds_rank_in_tier": float(rank),
                    **descs,
                }
                if i in valid:
                    proposal_rows.append(base_row)
                if chosen and key in rets:
                    result = rets[key]
                    rec = result["record"]
                    trace = traces_by_event.get(key, {})
                    score_key = trace.get("key") or rec.get("key") or rec.get("smiles")
                    score = scores_by_key.get(score_key) or scores_by_key.get(pred.get("canonical") or smiles, {})
                    sidx = score.get("success_index", rec.get("success_index"))
                    epoch = min(4, (int(sidx) - 1) // 600 if sidx is not None else tree_id // 18)
                    sentence = trace.get("sentence") or pred.get("sentence")
                    n_frags = _parse_n_frags(sentence)
                    ds, qed, sa = _f(rec.get("docking_affinity")), _f(rec.get("qed")), _f(rec.get("sa_raw"))
                    ok = rec.get("status", "ok") == "ok" and math.isfinite(ds) and math.isfinite(qed) and math.isfinite(sa)
                    beats = ok and (ds < cutoff)
                    std_hit = beats and (qed > STANDARD_QED_MIN) and (sa < STANDARD_SA_MAX)
                    strict_hit = beats and (qed > STRICT_QED_MIN) and (sa < STRICT_SA_MAX)
                    visit_seq += 1
                    decision_rows.append({
                        **base_row,
                        "visit_seq": visit_seq,
                        "real_ds": ds,
                        "real_qed": qed,
                        "real_sa": sa,
                        "mcts_reward": _f(result.get("mcts_reward")),
                        "is_affinity_hit": int(beats),
                        "is_std_hit": int(std_hit),
                        "is_strict_hit": int(strict_hit),
                        "success_index": sidx,
                        "search_epoch": float(epoch),
                        "n_fragments": float(n_frags),
                    })
    stats = {"cache_valid": len(scores_by_key), "cache_strict": cache_strict}
    return pd.DataFrame(proposal_rows), pd.DataFrame(decision_rows), stats


def _c1_prob(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, model.classes_ == 1].sum(axis=1)


def compute_forest_path_contributions(forest: RandomForestClassifier, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bias, contrib = np.zeros(len(X)), np.zeros(X.shape)
    if len(forest.classes_) == 1:
        return np.full(len(X), float(forest.classes_[0] == 1)), contrib
    for est in forest.estimators_:
        t = est.tree_
        p1 = t.value[:, 0, 1] / np.maximum(t.value[:, 0].sum(axis=1), 1e-12)
        csr = est.decision_path(X)
        nodes = csr.indices
        bias += p1[nodes[csr.indptr[:-1]]]
        internal = t.feature[nodes[:-1]] >= 0
        u, v = nodes[:-1][internal], nodes[1:][internal]
        rows = np.repeat(np.arange(len(X)), np.diff(csr.indptr) - 1)
        np.add.at(contrib, (rows, t.feature[u]), p1[v] - p1[u])
    return bias / len(forest.estimators_), contrib / len(forest.estimators_)


def _serialize_dt_compat(dt: DecisionTreeClassifier, features: list[str]) -> dict[str, Any]:
    t = dt.tree_
    values = t.value[:, 0]
    fractions = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    return {
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        "features": [features[j] if j >= 0 else None for j in t.feature],
        "thresholds": t.threshold.tolist(),
        "samples": t.n_node_samples.tolist(),
        "p1": fractions[:, dt.classes_ == 1].sum(axis=1).tolist(),
        "rules_text": export_text(dt, feature_names=features, decimals=3),
    }


def _numeric_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return frame.reindex(columns=features).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _calibration_bins(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (prob >= lo) & (prob <= hi)
        else:
            m = (prob >= lo) & (prob < hi)
        if m.any():
            mean_pred.append(float(prob[m].mean()))
            frac_pos.append(float(y[m].mean()))
    return {
        "mean_pred": mean_pred,
        "frac_pos": frac_pos,
        "pr_auc": float(average_precision_score(y, prob)) if y.any() else float("nan"),
        "brier": float(brier_score_loss(y, prob)),
    }


def _run_conditional_cv(frame: pd.DataFrame, features: list[str], label: str, regime: str) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    raw = _numeric_features(frame, features)
    y = frame[label].astype(int).to_numpy()
    targets = frame["target"].astype(str).to_numpy()
    groups = (frame["target"].astype(str) + ":" + frame["tree_id"].astype(str)).to_numpy()

    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=80, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=15, random_state=42, n_jobs=-1)

    oof = {"DT": np.empty(len(y), dtype=float), "RF": np.empty(len(y), dtype=float)}
    fold_indices = []
    # Verify zero cross-fold canonical molecule overlap!
    mol_keys = (frame["target"].astype(str) + "|" + frame["canonical_smiles"].astype(str)).to_numpy()
    max_overlap = 0
    for fold, (tr, va) in enumerate(GroupKFold(5).split(raw, y, groups), 1):
        overlap = len(set(mol_keys[tr]) & set(mol_keys[va]))
        max_overlap = max(max_overlap, overlap)
        med = raw.iloc[tr].median().fillna(0.0)
        xt = raw.iloc[tr].fillna(med).to_numpy(dtype=np.float32)
        xv = raw.iloc[va].fillna(med).to_numpy(dtype=np.float32)
        fold_indices.append((fold, va))
        oof["DT"][va] = _c1_prob(clone(dt).fit(xt, y[tr]), xv)
        oof["RF"][va] = _c1_prob(clone(rf).fit(xt, y[tr]), xv)
    assert max_overlap == 0, f"Cross-fold molecule overlap detected in {regime}: {max_overlap}"

    raw_baselines = {
        "Raw_NegPredDS": -frame["predicted_docking_affinity"].to_numpy(dtype=float),
        "Raw_NegPredDeltaDS": -frame["pred_ds_minus_median"].to_numpy(dtype=float),
        "Raw_NegPredMeanDS": -frame["predicted_mean_ds"].to_numpy(dtype=float),
        "Raw_PredPTop5": frame["predicted_p_top5"].to_numpy(dtype=float),
    }

    records = []
    for fold_label, idx in [("pooled", np.arange(len(y))), *fold_indices]:
        scopes = {"global": idx}
        if fold_label == "pooled":
            for t in TARGETS:
                scopes[t] = idx[targets[idx] == t]
        for target_scope, sub_idx in scopes.items():
            truth = y[sub_idx]
            pos = int(truth.sum())
            n = len(sub_idx)
            for est_name, scores in [*oof.items(), *raw_baselines.items()]:
                s = scores[sub_idx]
                valid = np.isfinite(s)
                if valid.sum() < 10 or np.unique(truth[valid]).size < 2:
                    roc, pr = float("nan"), float("nan")
                else:
                    roc = float(roc_auc_score(truth[valid], s[valid]))
                    pr = float(average_precision_score(truth[valid], s[valid]))
                records.append({
                    "regime": regime,
                    "fit_scope": "global_5fold",
                    "estimator": est_name,
                    "fold": fold_label,
                    "target": target_scope,
                    "n_samples": n,
                    "n_positives": pos,
                    "base_rate": float(pos / max(1, n)),
                    "roc_auc": roc,
                    "pr_auc": pr,
                })

    # Per-target independent 5-fold GroupKFold
    for t in TARGETS:
        t_mask = targets == t
        t_raw = raw.loc[t_mask]
        t_y = y[t_mask]
        t_groups = frame.loc[t_mask, "tree_id"].astype(str).to_numpy()
        t_mols = frame.loc[t_mask, "canonical_smiles"].astype(str).to_numpy()
        t_oof = {"DT": np.empty(len(t_y), dtype=float), "RF": np.empty(len(t_y), dtype=float)}
        for _, (tr, va) in enumerate(GroupKFold(5).split(t_raw, t_y, t_groups), 1):
            assert len(set(t_mols[tr]) & set(t_mols[va])) == 0
            med = t_raw.iloc[tr].median().fillna(0.0)
            xt = t_raw.iloc[tr].fillna(med).to_numpy(dtype=np.float32)
            xv = t_raw.iloc[va].fillna(med).to_numpy(dtype=np.float32)
            t_oof["DT"][va] = _c1_prob(clone(dt).fit(xt, t_y[tr]), xv)
            t_oof["RF"][va] = _c1_prob(clone(rf).fit(xt, t_y[tr]), xv)
        for est_name, s in t_oof.items():
            records.append({
                "regime": regime,
                "fit_scope": "within_target_5fold",
                "estimator": est_name,
                "fold": "pooled",
                "target": t,
                "n_samples": len(t_y),
                "n_positives": int(t_y.sum()),
                "base_rate": float(t_y.mean()),
                "roc_auc": float(roc_auc_score(t_y, s)),
                "pr_auc": float(average_precision_score(t_y, s)),
            })

    tr, va = list(GroupKFold(5).split(raw, y, groups))[-1]
    med = raw.iloc[tr].median().fillna(0.0)
    xt = raw.iloc[tr].fillna(med).to_numpy(dtype=np.float32)
    xv = raw.iloc[va].fillna(med).to_numpy(dtype=np.float32)
    fitted_rf = clone(rf).fit(xt, y[tr])

    def _ap_scorer(m, X_eval, y_eval):
        return average_precision_score(y_eval, _c1_prob(m, X_eval)) if y_eval.any() else 0.0

    perm = permutation_importance(fitted_rf, xv, y[va], scoring=_ap_scorer, n_repeats=5, random_state=42)
    imp_df = pd.DataFrame({
        "regime": regime,
        "feature": features,
        "mdi_importance": fitted_rf.feature_importances_,
        "perm_ap_mean": perm.importances_mean,
        "perm_ap_std": perm.importances_std,
    }).sort_values("perm_ap_mean", ascending=False)
    return records, imp_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    proposals_list, decisions_list = [], []
    cache_totals = {"cache_valid": 0, "cache_strict": 0}
    print("=== Loading raw seed-42 five-target logs ===")
    for t in TARGETS:
        eval_dir = args.runs_dir / "part1_v23_feasible_gated" / t / "seed42" / "evaluation"
        p_t, d_t, st = load_target_raw(eval_dir, t)
        cache_totals["cache_valid"] += st["cache_valid"]
        cache_totals["cache_strict"] += st["cache_strict"]
        n_raw = len(d_t)
        d_dedup = d_t.drop_duplicates(subset=["target", "canonical_smiles"], keep="first").reset_index(drop=True)
        print(f"  {t:5s}: raw={n_raw:5d} -> dedup={len(d_dedup):5d} (dup={n_raw-len(d_dedup):4d}, "
              f"tier1={int(d_dedup['is_tier1'].sum()):4d}, strict_hits={int(d_dedup['is_strict_hit'].sum()):4d} "
              f"| cache={st['cache_valid']}, cache_strict={st['cache_strict']})")
        proposals_list.append(p_t)
        decisions_list.append(d_dedup)

    decisions_dedup = pd.concat(decisions_list, ignore_index=True)
    proposals_all = pd.concat(proposals_list, ignore_index=True)
    kept_events = set(zip(decisions_dedup["target"], decisions_dedup["tree_id"],
                          decisions_dedup["batch_id"], decisions_dedup["node_id"]))
    event_mask = [
        (t, tr, b, n) in kept_events
        for t, tr, b, n in zip(proposals_all["target"], proposals_all["tree_id"],
                               proposals_all["batch_id"], proposals_all["node_id"])
    ]
    proposals_dedup = proposals_all.loc[event_mask].reset_index(drop=True)

    print(f"\n=== Global Deduplication Summary ===")
    print(f"  Raw proposals: {len(proposals_all)} -> Dedup-event proposals: {len(proposals_dedup)}")
    print(f"  Dedup unique-molecule leaf decisions: {len(decisions_dedup)}")
    print(f"  Strict-gated (is_tier1==1): {int(decisions_dedup['is_tier1'].sum())} "
          f"({100*decisions_dedup['is_tier1'].mean():.2f}%)")
    print(f"  Strict hits: {int(decisions_dedup['is_strict_hit'].sum())} "
          f"({100*decisions_dedup['is_strict_hit'].mean():.2f}% of dedup leaves; "
          f"{100*decisions_dedup['is_strict_hit'].sum()/decisions_dedup['is_tier1'].sum():.2f}% of strict-gated)")
    print(f"  Cache.sqlite total valid={cache_totals['cache_valid']}, strict={cache_totals['cache_strict']} "
          f"({100*cache_totals['cache_strict']/cache_totals['cache_valid']:.2f}%)")

    # 1. gate_sibling_audit.csv & epoch_dynamics.csv
    sib_metrics = ["qed", "sa_raw", "predicted_docking_affinity", "predicted_p_top5", "mw", "is_tier1"]
    p_sub = proposals_dedup[["target", "is_selected", *sib_metrics]]
    gate_audit = pd.concat([p_sub, p_sub.assign(target="global")]).groupby(
        ["target", "is_selected"], as_index=False
    )[sib_metrics].mean()
    gate_audit.to_csv(args.out_dir / "gate_sibling_audit.csv", index=False)

    # Also print comparison vs unfiltered gate_sibling_audit
    p_all_sub = proposals_all[["target", "is_selected", *sib_metrics]]
    gate_audit_raw = pd.concat([p_all_sub, p_all_sub.assign(target="global")]).groupby(
        ["target", "is_selected"], as_index=False
    )[sib_metrics].mean()
    print("\n=== Gate Sibling Audit (is_tier1 %) Dedup-event vs Raw ===")
    for t in (*TARGETS, "global"):
        d_sel = 100 * gate_audit[(gate_audit.target == t) & (gate_audit.is_selected == True)]["is_tier1"].iat[0]
        d_rej = 100 * gate_audit[(gate_audit.target == t) & (gate_audit.is_selected == False)]["is_tier1"].iat[0]
        r_sel = 100 * gate_audit_raw[(gate_audit_raw.target == t) & (gate_audit_raw.is_selected == True)]["is_tier1"].iat[0]
        r_rej = 100 * gate_audit_raw[(gate_audit_raw.target == t) & (gate_audit_raw.is_selected == False)]["is_tier1"].iat[0]
        print(f"  {t:6s}: dedup {d_rej:5.2f}% -> {d_sel:5.2f}% ({d_sel-d_rej:+5.2f}pp) | "
              f"raw {r_rej:5.2f}% -> {r_sel:5.2f}% ({r_sel-r_rej:+5.2f}pp)")

    ep_grp = decisions_dedup.groupby("search_epoch")
    epoch_df = ep_grp.agg(
        strict_hit_pct=("is_strict_hit", "mean"),
        std_hit_pct=("is_std_hit", "mean"),
        mean_ds=("real_ds", "mean"),
        mean_qed=("real_qed", "mean"),
        mean_sa=("real_sa", "mean"),
        tier1_rate_pct=("is_tier1", "mean"),
    ).reindex(range(5))
    for col in ("strict_hit_pct", "std_hit_pct", "tier1_rate_pct"):
        epoch_df[col] *= 100.0
    epoch_df.insert(0, "n_decisions", ep_grp.size().reindex(range(5), fill_value=0))
    epoch_df = epoch_df.reset_index()
    epoch_df.to_csv(args.out_dir / "epoch_dynamics.csv", index=False)
    print("\n=== Epoch Dynamics (Dedup) ===")
    print(epoch_df.round(3).to_string(index=False))

    # 2. Model A & Model B explainers (tree_model_cv_metrics.csv, tree_model_feature_importance.csv,
    #    tree_model_rules.json, model_b_path_contributions.csv.gz)
    cv_rows = []
    fi_rows = []
    rules_out = {}
    model_b_oof_rf = None
    model_b_paths = None

    specs = (
        ("A", proposals_dedup, SEL_FEATURES, "is_selected", 4, 50, 100, 10, 20),
        ("B", decisions_dedup, OUTCOME_FEATURES, "is_strict_hit", 3, 80, 200, 12, 15),
    )
    for name, frame, features, label, dt_depth, dt_leaf, n_trees, rf_depth, rf_leaf in specs:
        raw = _numeric_features(frame, features)
        y = frame[label].astype(int).to_numpy()
        targets_arr = frame["target"].astype(str).to_numpy()
        groups = (frame["target"].astype(str) + ":" + frame["tree_id"].astype(str)).to_numpy()

        dt = DecisionTreeClassifier(max_depth=dt_depth, min_samples_leaf=dt_leaf, random_state=42)
        fold_rf = RandomForestClassifier(n_estimators=n_trees, max_depth=rf_depth, min_samples_leaf=rf_leaf,
                                         random_state=42, n_jobs=-1)
        oof = {"DT": np.empty(len(y), dtype=float), "RF": np.empty(len(y), dtype=float)}
        folds = [("pooled", np.arange(len(y)))]

        mol_keys = (frame["target"].astype(str) + "|" + frame["canonical_smiles"].astype(str)).to_numpy()
        for fold, (tr, va) in enumerate(GroupKFold(5).split(raw, y, groups), 1):
            if name == "B":
                assert len(set(mol_keys[tr]) & set(mol_keys[va])) == 0, "Cross-fold leak in Model B!"
            med = raw.iloc[tr].median().fillna(0.0)
            xt = raw.iloc[tr].fillna(med).to_numpy(dtype=np.float32)
            xv = raw.iloc[va].fillna(med).to_numpy(dtype=np.float32)
            folds.append((fold, va))
            oof["DT"][va] = _c1_prob(clone(dt).fit(xt, y[tr]), xv)
            fitted_fold_rf = clone(fold_rf).fit(xt, y[tr])
            oof["RF"][va] = _c1_prob(fitted_fold_rf, xv)

        for fold_lbl, idx in folds:
            scopes = {"all": idx}
            if name == "B":
                for t in TARGETS:
                    scopes[t] = idx[targets_arr[idx] == t]
            for t_lbl, sub in scopes.items():
                truth = y[sub]
                for kind, prob in oof.items():
                    cv_rows.append({
                        "model": name,
                        "estimator": kind,
                        "fold": fold_lbl,
                        "target": t_lbl,
                        "n": len(sub),
                        "roc_auc": float(roc_auc_score(truth, prob[sub])) if np.unique(truth).size == 2 else float("nan"),
                        "pr_auc": float(average_precision_score(truth, prob[sub])) if truth.any() else float("nan"),
                    })

        # Permutation importance on last fold
        yv = y[va]
        xv_eval = xv
        if name == "A" and len(yv) > 20_000:
            xv_eval, yv = resample(xv, yv, stratify=yv, replace=False, n_samples=20_000, random_state=42)

        def _ap_sc(m, X_e, y_e):
            return average_precision_score(y_e, _c1_prob(m, X_e)) if y_e.any() else 0.0

        perm = permutation_importance(fitted_fold_rf, xv_eval, yv, scoring=_ap_sc, n_repeats=3, random_state=42)

        med_all = raw.median().fillna(0.0)
        X_all = raw.fillna(med_all).to_numpy(dtype=np.float32)
        rules_out[name] = _serialize_dt_compat(clone(dt).fit(X_all, y), features)

        rf_full = clone(fold_rf).fit(X_all, y)
        path_model, path_X = (fitted_fold_rf, xv_eval) if name == "A" else (rf_full, X_all)
        bias, delta = compute_forest_path_contributions(path_model, path_X)
        mean_abs = np.abs(delta).mean(axis=0)
        for j, feat in enumerate(features):
            fi_rows.append({
                "model": name,
                "feature": feat,
                "mean_abs_contrib": float(mean_abs[j]),
                "rf_mdi": float(rf_full.feature_importances_[j]),
                "permutation_mean": float(perm.importances_mean[j]),
                "permutation_std": float(perm.importances_std[j]),
            })
        if name == "B":
            model_b_oof_rf = oof["RF"].copy()
            pred_full = _c1_prob(rf_full, X_all)
            np.testing.assert_allclose(bias + delta.sum(axis=1), pred_full, rtol=1e-10, atol=1e-12)
            paths = frame[["target", "tree_id", "batch_id", "node_id", label, "real_ds", "real_qed", "real_sa"]].copy()
            paths["bias"] = bias
            paths["pred_prob"] = pred_full
            paths["oof_pred_prob"] = model_b_oof_rf
            order = np.argsort(-mean_abs, kind="stable")
            for j in order:
                paths[f"val_{features[j]}"] = X_all[:, j]
                paths[f"contrib_{features[j]}"] = delta[:, j]
            paths.to_csv(args.out_dir / "model_b_path_contributions.csv.gz", index=False)
            model_b_paths = paths

    cv_df = pd.DataFrame(cv_rows)
    fi_df = pd.DataFrame(fi_rows)
    cv_df.to_csv(args.out_dir / "tree_model_cv_metrics.csv", index=False)
    fi_df.to_csv(args.out_dir / "tree_model_feature_importance.csv", index=False)
    (args.out_dir / "tree_model_rules.json").write_text(
        json.dumps(rules_out, indent=2, allow_nan=False), encoding="utf-8"
    )

    # 3. Conditional strict-gated OOF metrics (fig4c_conditional_oof_metrics_dedup.csv)
    all_cond_metrics = []
    all_cond_imps = []
    m_u, i_u = _run_conditional_cv(decisions_dedup, OUTCOME_FEATURES, "is_strict_hit", "unconditional_all_leaves")
    all_cond_metrics.extend(m_u)
    all_cond_imps.append(i_u)

    tier1 = decisions_dedup[decisions_dedup["is_tier1"] == 1].reset_index(drop=True)
    m_c, i_c = _run_conditional_cv(tier1, COND_FEATURES, "is_strict_hit", "conditional_strict_gated")
    all_cond_metrics.extend(m_c)
    all_cond_imps.append(i_c)

    m_cd, i_cd = _run_conditional_cv(tier1, COND_FEATURES_WITH_NORM_DS, "is_strict_hit", "conditional_strict_gated_delta_ds")
    all_cond_metrics.extend(m_cd)
    all_cond_imps.append(i_cd)

    cond_df = pd.DataFrame(all_cond_metrics)
    cond_df.to_csv(args.out_dir / "fig4c_conditional_oof_metrics_dedup.csv", index=False)
    pd.concat(all_cond_imps, ignore_index=True).to_csv(
        args.out_dir / "fig4c_conditional_feature_importance_dedup.csv", index=False
    )

    # 4. Build figs3_whitebox_data_dedup.json
    fi_a = fi_df[fi_df["model"] == "A"].sort_values("mean_abs_contrib", ascending=False).head(8)
    fi_b = fi_df[fi_df["model"] == "B"].sort_values("mean_abs_contrib", ascending=False).head(8)
    feats_b = fi_b["feature"].tolist()

    a_folds_rf = cv_df[(cv_df.model == "A") & (cv_df.estimator == "RF") & (cv_df.fold.isin([1, 2, 3, 4, 5]))]["roc_auc"].to_numpy()
    a_folds_dt = cv_df[(cv_df.model == "A") & (cv_df.estimator == "DT") & (cv_df.fold.isin([1, 2, 3, 4, 5]))]["roc_auc"].to_numpy()

    per_target_saabas = {}
    for t in TARGETS:
        sub = model_b_paths[model_b_paths["target"] == t]
        per_target_saabas[t] = {f: float(sub[f"contrib_{f}"].abs().mean()) for f in feats_b}

    y_all = decisions_dedup["is_strict_hit"].astype(int).to_numpy()
    calibration = {}
    for t in TARGETS:
        m = (decisions_dedup["target"] == t).to_numpy()
        calibration[t] = _calibration_bins(y_all[m], model_b_oof_rf[m], n_bins=10)
    calibration["global"] = _calibration_bins(y_all, model_b_oof_rf, n_bins=10)

    figs3_json = {
        "rules_b": rules_out["B"],
        "model_a_fi": [
            {"feature": r["feature"], "mean_abs_contrib": float(r["mean_abs_contrib"])}
            for _, r in fi_a.iterrows()
        ],
        "model_a_cv": {
            "rf_mean": float(a_folds_rf.mean()),
            "rf_sd": float(a_folds_rf.std(ddof=1)),
            "dt_mean": float(a_folds_dt.mean()),
            "dt_sd": float(a_folds_dt.std(ddof=1)),
        },
        "feats_b": feats_b,
        "per_target_saabas": per_target_saabas,
        "calibration": calibration,
    }
    (args.out_dir / "figs3_whitebox_data_dedup.json").write_text(
        json.dumps(figs3_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Print comprehensive verification summary
    print("\n=== Model B Depth-3 Decision Tree Rules (Dedup) ===")
    print(rules_out["B"]["rules_text"])
    rb = rules_out["B"]
    for i in range(len(rb["samples"])):
        print(f"  node {i}: feat={rb['features'][i]}, thr={rb['thresholds'][i]:.4f}, "
              f"n={rb['samples'][i]}, p1={100*rb['p1'][i]:.2f}%, left={rb['children_left'][i]}, right={rb['children_right'][i]}")

    print("\n=== Model A & B CV Summary (Pooled) ===")
    print(cv_df[cv_df["fold"] == "pooled"].round(4).to_string(index=False))

    print("\n=== Table S5 Conditional OOF Summary ===")
    show_rows = cond_df[
        ((cond_df["fit_scope"] == "global_5fold") & (cond_df["fold"] == "pooled") & (cond_df["target"] == "global")) |
        ((cond_df["fit_scope"] == "within_target_5fold") & (cond_df["regime"] == "conditional_strict_gated")) |
        ((cond_df["fit_scope"] == "global_5fold") & (cond_df["fold"] == "pooled") & (cond_df["regime"] == "conditional_strict_gated") & (cond_df["estimator"].isin(["Raw_NegPredDS", "Raw_NegPredDeltaDS"])))
    ]
    print(show_rows[["regime", "fit_scope", "estimator", "target", "n_samples", "n_positives", "roc_auc", "pr_auc"]].round(4).to_string(index=False))

    print("\n=== Model B Top-8 Saabas Features (Dedup) ===")
    print(fi_b[["feature", "mean_abs_contrib", "rf_mdi", "permutation_mean"]].round(4).to_string(index=False))
    print("\n=== Calibration Global Brier & PR-AUC ===")
    for k in (*TARGETS, "global"):
        print(f"  {k:6s}: pr_auc={calibration[k]['pr_auc']:.4f}, brier={calibration[k]['brier']:.4f}")
    print("\nRECOMPUTE_FIG4_DEDUP_DONE")


if __name__ == "__main__":
    main()
