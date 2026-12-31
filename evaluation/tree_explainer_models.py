"""Explain MCTS selections and strict hits with grouped validation and exact forest paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils import resample

from pyxis.config import BENCHMARK5_TARGETS
from evaluation.tree_interpretability import (
    OUTCOME_FEATURES, SEL_FEATURES, _class_one_probability, _fragment_to_rdkit_smiles, _json_scalar,
    _parse_brics_fragments, compute_fragment_enrichment, compute_gate_and_dynamics_summaries,
    compute_tier_dynamics, load_target_trace_data,
)


def compute_forest_path_contributions(forest: RandomForestClassifier, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum each visited edge's class-1 probability change under its parent's feature."""
    bias, contrib = np.zeros(len(X)), np.zeros(X.shape)
    if len(forest.classes_) == 1:
        return np.full(len(X), float(forest.classes_[0] == 1)), contrib
    for est in forest.estimators_:
        t = est.tree_
        p1 = t.value[:, 0, 1] / np.maximum(t.value[:, 0].sum(axis=1), 1e-12)
        csr = est.decision_path(X)
        nodes = csr.indices
        bias += p1[nodes[csr.indptr[:-1]]]
        # Each row ends in a leaf. Only internal nodes have a successor in the same row.
        internal = t.feature[nodes[:-1]] >= 0
        u, v = nodes[:-1][internal], nodes[1:][internal]
        rows = np.repeat(np.arange(len(X)), np.diff(csr.indptr) - 1)
        np.add.at(contrib, (rows, t.feature[u]), p1[v] - p1[u])
    return bias / len(forest.estimators_), contrib / len(forest.estimators_)


def _serialize_dt(dt: DecisionTreeClassifier, features: list[str]) -> dict[str, Any]:
    t = dt.tree_
    values = t.value[:, 0]
    fractions = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    return dict(children_left=t.children_left.tolist(), children_right=t.children_right.tolist(),
                feature=[features[j] if j >= 0 else None for j in t.feature], threshold=t.threshold.tolist(),
                n_node_samples=t.n_node_samples.tolist(), classes=dt.classes_.tolist(),
                p1=fractions[:, dt.classes_ == 1].sum(axis=1).tolist(),
                counts=(fractions * t.weighted_n_node_samples[:, None]).round(12).tolist(),
                rules_text=export_text(dt, feature_names=features, decimals=3))


def _numeric_features(frame, features):
    raw = frame.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    if "is_exploitation" in features:
        raw["is_exploitation"] = frame["branch"].eq("exploitation").astype(float)
    return raw.astype(float).replace([np.inf, -np.inf], np.nan)


def _heldout_ap(model, X, y):
    return average_precision_score(y, _class_one_probability(model, X)) if y.any() else 0.0


def fit_tree_explainers(proposals_df: pd.DataFrame, decisions_df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Report fold and pooled out-of-fold scores. Permutation importance is the held-out drop in AP."""
    metrics, importance, rules = [], [], {}
    for name, frame, features, label, depth, leaf, trees, rf_depth, rf_leaf in (
        ("A", proposals_df, SEL_FEATURES, "is_selected", 4, 50, 100, 10, 20),
        ("B", decisions_df, OUTCOME_FEATURES, "is_strict_hit", 3, 80, 200, 12, 15),
    ):
        raw, y = _numeric_features(frame, features), frame[label].astype(int).to_numpy()
        targets = frame["target"].astype(str).to_numpy()
        groups = frame["target"].astype(str) + ":" + frame["tree_id"].astype(str)
        dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42)
        fold_rf = RandomForestClassifier(n_estimators=trees, max_depth=rf_depth, min_samples_leaf=rf_leaf,
                                         random_state=42, n_jobs=-1)
        oof = {kind: np.empty(len(y)) for kind in ("DT", "RF")}
        folds = [("pooled", np.arange(len(y)))]
        for fold, (train, valid) in enumerate(GroupKFold(5).split(raw, y, groups), 1):
            medians = raw.iloc[train].median().fillna(0)
            xt, xv = (raw.iloc[idx].fillna(medians).to_numpy(dtype=np.float32) for idx in (train, valid))
            folds.append((fold, valid))
            for kind, model in (("DT", dt), ("RF", fold_rf)):
                oof[kind][valid] = _class_one_probability(model.fit(xt, y[train]), xv)
        for fold, rows in folds:
            scopes = {"global": rows}
            if name == "B":
                scopes.update({t: rows[targets[rows] == t] for t in np.unique(targets[rows])})
            for target, idx in scopes.items():
                truth = y[idx]
                for kind, prob in oof.items():
                    metrics.append(dict(model=name, estimator=kind, fold=fold, target=target, n_samples=len(idx),
                                        roc_auc=roc_auc_score(truth, prob[idx]) if np.unique(truth).size == 2 else np.nan,
                                        pr_auc=average_precision_score(truth, prob[idx]) if truth.any() else np.nan))

        yv = y[valid]
        if name == "A" and len(yv) > 20_000:
            xv, yv = resample(xv, yv, stratify=yv, replace=False, n_samples=20_000, random_state=42)
        perm = permutation_importance(fold_rf, xv, yv, scoring=_heldout_ap, n_repeats=3, random_state=42)
        medians = raw.median().fillna(0)
        X = raw.fillna(medians).to_numpy(dtype=np.float32)
        rules[f"model_{name.lower()}"] = dict(_serialize_dt(dt.fit(X, y), features), imputation_medians=medians.to_dict())
        rf = clone(fold_rf).fit(X, y)
        path_model, path_X = (fold_rf, xv) if name == "A" else (rf, X)
        bias, delta = compute_forest_path_contributions(path_model, path_X)
        mean_abs = np.abs(delta).mean(axis=0)
        order = np.argsort(-mean_abs, kind="stable")
        importance.append(pd.DataFrame(dict(model=name, feature=features, mdi_importance=rf.feature_importances_,
                                            perm_importance_mean=perm.importances_mean, perm_importance_std=perm.importances_std,
                                            mean_abs_path_contrib=mean_abs)).iloc[order])
        if name == "B":
            pred = _class_one_probability(rf, X)
            paths = frame[["target", label, "real_ds", "real_qed", "real_sa"]].copy()
            paths.insert(2, "pred_prob", pred)
            for j in order[:12]:
                paths[f"val_{features[j]}"], paths[f"contrib_{features[j]}"] = X[:, j], delta[:, j]
            result = dict(rf_b=rf, outcome_features=features, bias_b=bias, contribs_b=delta, pred_b=pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out_dir / "tree_model_cv_metrics.csv", index=False)
    pd.concat(importance).to_csv(out_dir / "tree_model_feature_importance.csv", index=False)
    (out_dir / "tree_model_rules.json").write_text(json.dumps(rules, indent=2, allow_nan=False), encoding="utf-8")
    paths.to_csv(out_dir / "model_b_path_contributions.csv.gz", index=False)
    return result


def _informative_siblings(siblings, chosen):
    affinity, tier1 = siblings["predicted_docking_affinity"], siblings["is_tier1"].astype(bool)
    picks = {}
    for reason, score in (("Best predicted docking outside Tier 1", affinity.where(~tier1)),
                          ("Closest Tier 1 docking competitor", (affinity - chosen["predicted_docking_affinity"]).abs().where(tier1)),
                          ("Lowest QED", siblings["qed"]), ("Highest SA", -siblings["sa_raw"])):
        remaining = score.drop(index=list(picks)).dropna()
        if not remaining.empty:
            picks[remaining.idxmin()] = reason
    fallback = affinity.drop(index=list(picks)).sort_values(kind="stable").head(4 - len(picks))
    picks.update(dict.fromkeys(fallback.index, "Next best predicted docking"))
    return [{**{k: _json_scalar(v) for k, v in siblings.loc[i].items()}, "comparison": reason}
            for i, reason in picks.items()]


def extract_mcts_case_studies(proposals_df, decisions_df, out_dir, expl, active_catalog_csv: Path | None = None):
    batch = ["target", "tree_id", "batch_id", "node_id"]
    rejected = proposals_df.loc[~proposals_df["is_selected"].astype(bool)].drop_duplicates([*batch, "cand_idx"])
    siblings = rejected.reset_index(drop=True).groupby(batch, sort=False)
    catalog = {}
    if active_catalog_csv is not None:
        records = pd.read_csv(active_catalog_csv)
        key = next((k for k in ("smiles", "smiles_iso", "generated_smiles") if k in records), "smiles")
        catalog = {(r["target"], r[key]): r for r in records.dropna(subset=[key]).to_dict("records")}
    d = decisions_df.reset_index(drop=True).assign(pred_prob=expl["pred_b"])
    eligible = d[d.is_strict_hit.eq(1) & d.sentence.notna() & d.n_fragments.ge(2)].copy()
    eligible["catalog_hit"] = [(t, s) in catalog for t, s in zip(eligible.target, eligible.smiles)]
    eligible = eligible.join(siblings.size().rename("n_rejected"), on=batch)
    eligible = eligible[eligible.n_rejected.ge(6) & (eligible.catalog_hit | eligible.n_fragments.ge(3))]
    ranked = eligible.sort_values(["catalog_hit", "pred_prob", "real_ds"], ascending=[False, False, True], kind="stable")
    features = expl["outcome_features"]
    raw = _numeric_features(d, features)
    medians = raw.median().fillna(0)
    cases = []
    for target in ("jak2", "parp1", "braf", "5ht1b"):
        for i, row in ranked[ranked.target.eq(target)].iterrows():
            tokens = _parse_brics_fragments(row.sentence)
            if len(tokens) < (2 if row.catalog_hit else 3):
                continue
            delta = expl["contribs_b"][i]
            order = np.argsort(-np.abs(delta), kind="stable")
            values = raw.iloc[i].fillna(medians).to_numpy(dtype=np.float32)
            top = [dict(feature=features[j], value=float(values[j]), contribution=float(delta[j])) for j in order[:8]]
            match = catalog.get((target, row.smiles))
            cases.append({
                **{k: _json_scalar(v) for k, v in row.items()},
                "active_match": {k: _json_scalar(v) for k, v in match.items()} if match else None,
                "fragments": [dict(raw=t, rdkit_smiles=_fragment_to_rdkit_smiles(t)) for t in tokens],
                "rejected_siblings": _informative_siblings(siblings.get_group(tuple(row[batch])), row),
                "waterfall": dict(bias=float(expl["bias_b"][i]), pred_prob=float(row.pred_prob),
                                  top_contributions=top, other_contribution=float(delta[order[8:]].sum())),
            })
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mcts_case_studies.json").write_text(json.dumps(cases, indent=2, allow_nan=False), encoding="utf-8")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", default="part1_v23_feasible_gated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--active-catalog", type=Path)
    args = parser.parse_args()
    proposals, decisions, fragments = [], [], []
    for target in BENCHMARK5_TARGETS:
        data = load_target_trace_data(args.runs_dir / args.arm / target / f"seed{args.seed}" / "evaluation", target)
        proposals.append(data["proposals_df"])
        decisions.append(data["decisions_df"])
        fragments.append(compute_fragment_enrichment(decisions[-1], data["traces_by_key"], data["scores_by_key"], target))
    p, d = pd.concat(proposals, ignore_index=True), pd.concat(decisions, ignore_index=True)
    gate, epoch, depth = compute_gate_and_dynamics_summaries(p, d)
    tiers = compute_tier_dynamics(d)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("gate_sibling_audit", gate), ("epoch_dynamics", epoch), ("depth_dynamics", depth),
                        ("tier_summary", tiers), ("fragment_enrichment", pd.concat(fragments, ignore_index=True))):
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    expl = fit_tree_explainers(p, d, args.out_dir)
    cases = extract_mcts_case_studies(p, d, args.out_dir, expl, args.active_catalog)
    print(tiers[tiers.target.eq("global")].round(3).to_string(index=False))
    scores = pd.read_csv(args.out_dir / "tree_model_cv_metrics.csv")
    print(scores[scores.fold.eq("pooled")].round(3).to_string(index=False))
    print(f"Wrote {len(cases)} case studies to {args.out_dir}")


if __name__ == "__main__":
    main()
