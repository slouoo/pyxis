"""Relate rollout choices to their siblings, docking outcomes, and BRICS fragments."""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from scipy.stats import fisher_exact
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from pyxis.config import (
    BENCHMARK5_ACTIVE_MEDIANS, BENCHMARK5_TARGETS, STANDARD_QED_MIN, STANDARD_SA_MAX,
    STRICT_QED_MIN, STRICT_SA_MAX,
)

RDLogger.DisableLog("rdApp.*")
_DEFAULT_ARM = "part1_v23_feasible_gated"
_BATCH = ["target", "tree_id", "batch_id", "node_id"]
# Fixed missing-value encoding for fitting and prediction. Exports retain the raw values.
_MISSING = -999.0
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
_DESCRIPTORS = {
    "mw": Descriptors.MolWt, "heavy_atoms": rdMolDescriptors.CalcNumHeavyAtoms,
    "logp": Descriptors.MolLogP, "tpsa": rdMolDescriptors.CalcTPSA,
    "hbd": Lipinski.NumHDonors, "hba": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds, "aromatic_rings": Lipinski.NumAromaticRings,
    "fsp3": rdMolDescriptors.CalcFractionCSP3,
    "chiral_centers": lambda mol: len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
}


@lru_cache(maxsize=65536)
def _compute_mol_descriptors(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    if mol is None or not mol.GetNumAtoms():
        return dict.fromkeys(_DESCRIPTORS, math.nan)
    return {name: float(calc(mol)) for name, calc in _DESCRIPTORS.items()}


def _parse_brics_fragments(sentence: str) -> list[str]:
    tokens = "".join((sentence or "").split()).replace("[BOS]", "").replace("[EOS]", "")
    return [fragment for fragment in tokens.split("[SEP]") if fragment]


def _fragment_to_rdkit_smiles(frag_token_str: str) -> str:
    smiles = re.sub(r"\[PORT_([1-5])\]", r"[\1*]", "".join(frag_token_str.split()))
    mol = Chem.MolFromSmiles(smiles)
    # Canonicalization removes optional bond separators and preserves charges and biaryl single bonds.
    return Chem.MolToSmiles(mol) if mol is not None and mol.GetNumAtoms() else frag_token_str


def load_target_trace_data(eval_dir: Path, target: str) -> dict[str, Any]:
    """Attach first-success sentences by event identity and cached scores by molecule identity."""
    cutoff = BENCHMARK5_ACTIVE_MEDIANS[target]
    scores_by_key, traces_by_key, traces_by_event = {}, {}, {}
    uri = (eval_dir / "cache.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for key, index, record, payload in db.execute("""
            SELECT s.key, s.success_index, s.record, t.trace_json FROM scores s
            LEFT JOIN successful_traces t ON s.key=t.key WHERE s.valid=1 AND s.success_index IS NOT NULL"""):
            scores_by_key[key] = dict(json.loads(record), success_index=index)
            if payload is None:
                continue
            raw = json.loads(payload)
            trace = {k: raw.get(k) for k in ("tree_id", "batch_id", "node_id", "selected_index", "sentence")}
            trace.update(key=key, success_index=index, fragments=_parse_brics_fragments(trace["sentence"]))
            traces_by_key[key] = trace
            traces_by_event[trace["tree_id"], trace["batch_id"], trace["node_id"]] = trace
    context = ["cur_step", "prefix_heavy_atoms", "penalty_scale", "branch"]
    predicted = ["predicted_docking_affinity", "predicted_mean_ds", "predicted_quantile_ds",
                 "predicted_std_ds", "predicted_p_top5", "qed", "sa_raw"]
    metrics = [predicted[0], "qed", "sa_raw"]
    columns = ["target", "tree_id", "batch_id", "node_id", "node_depth", *context, "cand_idx", "is_selected",
               "is_tier1", "is_tier2", "active_tier", "n_tier1_in_batch", "n_valid_in_batch", *predicted, "smiles",
               "pred_ds_margin_vs_sib_med", "qed_margin_vs_sib_med", "sa_margin_vs_sib_med", "pred_ds_rank_in_tier"]
    extras = ["real_ds", "real_qed", "real_sa", "mcts_reward", "is_std_hit", "is_strict_hit",
              "success_index", "search_epoch", "n_fragments", "sentence"]
    proposals, decisions = [], []
    for path in sorted((eval_dir / "proposals").glob("*.jsonl")):
        tree_id = int(path.stem)
        events = {"selection": {}, "score_return": {}}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    event = json.loads(line)
                    if event["event"] == "selection":
                        events["selection"][tree_id, event["batch_id"], event["node_id"]] = event
                    elif event["event"] == "score_return" and event.get("batch_id") is not None:
                        events["score_return"].setdefault((tree_id, event["batch_id"], event["node_id"]), event)
        for key, selection in events["selection"].items():
            predictions = selection["predictions"]
            valid = {i: p for i, p in enumerate(predictions) if p.get("status") == "ok" and p.get(metrics[0]) is not None}
            strict = {i for i, p in valid.items() if p["qed"] > STRICT_QED_MIN and p["sa_raw"] < STRICT_SA_MAX}
            standard = {i for i, p in valid.items() if p["qed"] > STANDARD_QED_MIN and p["sa_raw"] < STANDARD_SA_MAX}
            tiers = {i: 1 if i in strict else 2 if i in standard else 3 for i in valid}
            tier = min(tiers.values(), default=3)
            values = {i: [p[k] for k in metrics] for i, p in valid.items()}
            depth = key[2].count("-")
            batch = (target, *key, depth, *(selection.get(k) for k in context))
            for i, pred in enumerate(predictions):
                chosen = i == selection["selected_index"]
                if i not in valid and not chosen:
                    continue
                siblings = [v for j, v in values.items() if j != i]
                # Positive margins indicate better docking, QED or SA than the other valid candidates.
                margins = ((np.median(siblings, axis=0) - values[i]) * [1, -1, 1]
                           if i in valid and siblings else (math.nan,) * 3)
                rank = math.nan
                if i in valid:
                    rank = 1 + sum(values[j][0] < values[i][0] for j in valid if tiers[j] == tiers[i])
                smiles = pred.get("smiles") or pred.get("canonical") or ""
                row = (*batch, i, chosen, i in strict, i in standard, tier, len(strict), len(valid),
                       *(pred.get(k, math.nan) for k in predicted), smiles, *margins, rank,
                       *_compute_mol_descriptors(smiles).values())
                if i in valid:
                    proposals.append(row)
                if chosen and key in events["score_return"]:
                    result = events["score_return"][key]
                    record = result["record"]
                    trace = traces_by_event.get(key, {})
                    score_key = trace.get("key") or record.get("key") or record.get("smiles")
                    score = scores_by_key.get(score_key) or scores_by_key.get(pred.get("canonical") or smiles, {})
                    index = score.get("success_index", record.get("success_index"))
                    epoch = min(4, (index - 1) // 600 if index is not None else tree_id // 18)
                    sentence = trace.get("sentence") or pred.get("sentence")
                    n_fragments = len(_parse_brics_fragments(sentence)) if sentence is not None else math.nan
                    ds, qed, sa = np.asarray([record.get(k) for k in ("docking_affinity", "qed", "sa_raw")], dtype=float)
                    beats = record.get("status", "ok") == "ok" and ds < cutoff
                    std_hit = beats and qed > STANDARD_QED_MIN and sa < STANDARD_SA_MAX
                    strict_hit = beats and qed > STRICT_QED_MIN and sa < STRICT_SA_MAX
                    decisions.append((*row, ds, qed, sa, result.get("mcts_reward"), std_hit, strict_hit, index, epoch,
                                      n_fragments, sentence))
    decisions_df = pd.DataFrame(decisions, columns=[*columns, *_DESCRIPTORS, *extras])
    return {"proposals_df": pd.DataFrame(proposals, columns=[*columns, *_DESCRIPTORS]),
            "decisions_df": decisions_df,
            "traces_by_key": traces_by_key, "scores_by_key": scores_by_key}


def compute_forest_path_contributions(
    forest: RandomForestClassifier | ExtraTreesClassifier, X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row root bias and exact Saabas contributions to class-1 probability."""
    if forest.n_outputs_ != 1 or not np.isin(forest.classes_, [0, 1]).all():
        raise ValueError("Path contributions require a single binary outcome encoded as 0/1")
    contributions = np.zeros((X.shape[0], forest.n_features_in_), dtype=float)
    if len(forest.classes_) == 1:
        return np.full(X.shape[0], float(forest.classes_[0])), contributions

    root_sum = 0.0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0]
        probability = counts[:, 1] / np.maximum(counts.sum(axis=1), 1e-12)
        root_sum += probability[0]
        parents = np.flatnonzero(tree.children_left != tree.children_right)
        # Each non-root node holds its incoming probability change in its parent's feature.
        # The CSR path product sums exactly the incoming edges visited by each sample.
        incoming = np.zeros((tree.node_count, forest.n_features_in_), dtype=float)
        for children in (tree.children_left[parents], tree.children_right[parents]):
            incoming[children, tree.feature[parents]] = probability[children] - probability[parents]
        contributions += estimator.decision_path(X) @ incoming
    n_trees = len(forest.estimators_)
    return np.full(X.shape[0], root_sum / n_trees), contributions / n_trees


def _feature_values(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if "is_exploitation" in features:
        frame = frame.assign(is_exploitation=frame["branch"].eq("exploitation").astype(float))
    return frame[features].astype(float).replace([np.inf, -np.inf], np.nan)


def _class_one_probability(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, model.classes_ == 1].sum(axis=1)


def _negative_brier(model, X: np.ndarray, y: np.ndarray) -> float:
    return -float(np.mean((_class_one_probability(model, X) - y) ** 2))


def _grouped_cv(X, y, groups, estimators, model_name, target):
    """Score pooled out-of-fold predictions. Each per-target model trains on that target's trees."""
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups) if n_groups >= 2 else 0
    oof = {name: np.full(len(y), np.nan) for name in estimators}
    perm_mean = np.full(X.shape[1], np.nan)
    perm_std = perm_mean.copy()
    if n_splits:
        for fold, (train, valid) in enumerate(GroupKFold(n_splits).split(X, y, groups), start=1):
            X_train, X_valid = X[train], X[valid]
            for name, template in estimators.items():
                fitted = clone(template).fit(X_train, y[train])
                oof[name][valid] = _class_one_probability(fitted, X_valid)
                if target == "global" and name == "RF" and fold == n_splits:
                    perm = permutation_importance(fitted, X_valid, y[valid], scoring=_negative_brier,
                                                  n_repeats=5, random_state=42)
                    perm_mean, perm_std = perm.importances_mean, perm.importances_std
    metrics = [
        {"model": model_name, "estimator": name, "scope": "global" if target == "global" else "per_target",
         "target": target, "n_samples": len(y), "n_groups": n_groups, "n_splits": n_splits,
         "base_rate": y.mean(), "roc_auc": roc_auc_score(y, prob) if n_splits and np.unique(y).size == 2 else np.nan,
         "pr_auc": average_precision_score(y, prob) if n_splits and y.any() else np.nan}
        for name, prob in oof.items()
    ]
    return metrics, perm_mean, perm_std


def _tree_rules(model: DecisionTreeClassifier, features: list[str]) -> dict[str, Any]:
    tree = model.tree_
    values = tree.value[:, 0]
    # sklearn versions store either counts or proportions. Recover counts for the diagram.
    counts = np.rint(values / values.sum(axis=1, keepdims=True) * tree.weighted_n_node_samples[:, None])
    nodes = []
    for i in range(tree.node_count):
        left, right = int(tree.children_left[i]), int(tree.children_right[i])
        nodes.append({
            "node_id": i, "feature": features[tree.feature[i]] if left != right else None,
            "threshold": float(tree.threshold[i]) if left != right else None,
            "n_samples": int(tree.n_node_samples[i]), "class_counts": counts[i].astype(int).tolist(),
            "left": left if left != right else None, "right": right if left != right else None,
        })
    return {"features": features, "classes": model.classes_.tolist(), "missing_value": _MISSING,
            "nodes": nodes, "export_text": export_text(model, feature_names=features, decimals=4)}


def fit_tree_explainers(proposals_df: pd.DataFrame, decisions_df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Fit both explainers and export grouped CV, RF importances, DT rules and Model B paths.

    PR-AUC is average precision. Permutation importance is the increase in held-out Brier loss.
    Path matrices use the input row order, independently of DataFrame index labels.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, importances, rules, result = [], [], {}, {}
    specs = (
        ("A", proposals_df, SEL_FEATURES, "is_selected",
         DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=42),
         RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1)),
        ("B", decisions_df, OUTCOME_FEATURES, "is_strict_hit",
         DecisionTreeClassifier(max_depth=3, min_samples_leaf=80, random_state=42),
         RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=15, random_state=42, n_jobs=-1)),
    )
    for name, frame, features, label, dt, rf in specs:
        if frame.empty:
            raise ValueError(f"Model {name} has no observations for {label}")
        raw = _feature_values(frame, features)
        X = raw.fillna(_MISSING).to_numpy(dtype=np.float32)
        y = frame[label].astype(int).to_numpy()
        groups = (frame["target"] + ":" + frame["tree_id"].astype(str)).to_numpy()
        estimators = {"DT": dt, "RF": rf}
        scores, perm_mean, perm_std = _grouped_cv(X, y, groups, estimators, name, "global")
        metrics.extend(scores)
        for target, positions in frame.groupby("target", sort=True).indices.items():
            scores, _, _ = _grouped_cv(X[positions], y[positions], groups[positions], estimators, name, target)
            metrics.extend(scores)

        rules[f"model_{name.lower()}"] = _tree_rules(dt.fit(X, y), features)
        rf.fit(X, y)
        bias, contribs = compute_forest_path_contributions(rf, X)
        probability = _class_one_probability(rf, X)
        np.testing.assert_allclose(bias + contribs.sum(axis=1), probability, rtol=1e-10, atol=1e-12)
        importance = pd.DataFrame({
            "model": name, "estimator": "RF", "feature": features, "mdi_importance": rf.feature_importances_,
            "perm_importance_mean": perm_mean, "perm_importance_std": perm_std,
            "mean_abs_path_contrib": np.abs(contribs).mean(axis=0),
            "mean_signed_contrib_pos": contribs[y == 1].mean(axis=0) if (y == 1).any() else np.nan,
            "mean_signed_contrib_neg": contribs[y == 0].mean(axis=0) if (y == 0).any() else np.nan,
        }).sort_values("mean_abs_path_contrib", ascending=False, kind="stable")
        importances.append(importance)
        if name == "B":
            paths = frame[[*_BATCH, label, "real_ds", "real_qed", "real_sa"]].copy()
            paths["bias"], paths["pred_prob"] = bias, probability
            for feature in importance["feature"]:
                paths[feature] = raw[feature].to_numpy()
                paths[f"contrib_{feature}"] = contribs[:, features.index(feature)]
            paths.to_csv(out_dir / "model_b_path_contributions.csv.gz", index=False)
            result.update(rf_model_b=rf, outcome_features=features, contribs_b=contribs, bias_b=bias)
    pd.DataFrame(metrics).to_csv(out_dir / "tree_model_cv_metrics.csv", index=False)
    pd.concat(importances, ignore_index=True).to_csv(out_dir / "tree_model_feature_importance.csv", index=False)
    (out_dir / "tree_model_rules.json").write_text(json.dumps(rules, indent=2, allow_nan=False), encoding="utf-8")
    return result


@lru_cache(maxsize=32768)
def _isomeric_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else ""


def _match_rank(target: str, match: dict) -> tuple[bool, float]:
    similarity = match.get("tanimoto", 0.0)
    preferred = ((target == "jak2" and match.get("best_potency_nm") in (16, 72)) or
                 (target == "parp1" and abs(similarity - 0.860) < 0.0005))
    return preferred, similarity


def _active_matches(path: Path | None, arm: str) -> dict:
    """Index catalog evidence by target and the generated isomer, preserving the reference's potency."""
    matches = {}
    if path is None:
        return matches
    catalog = pd.read_csv(path)
    if "arm" in catalog:
        catalog = catalog[catalog["arm"] == arm]
    fields = ("tanimoto", "best_potency_nm", "best_endpoint", "matched_active_smiles", "match_type",
              "active_sources", "chembl_ids", "bindingdb_ids")
    for record in catalog.to_dict("records"):
        record = {k: v for k, v in record.items() if pd.notna(v)}
        smiles = _isomeric_smiles(record.get("smiles_iso") or record.get("generated_smiles") or record.get("smiles", ""))
        if not smiles:
            continue
        key = (record["target"], smiles)
        match = {k: record[k] for k in fields if k in record}
        if "min_potency_nm" in record:
            match.setdefault("best_potency_nm", record["min_potency_nm"])
        if "endpoint" in record:
            match.setdefault("best_endpoint", record["endpoint"])
        if record.get("match_type") == "exact_iso":
            match.setdefault("tanimoto", 1.0)
        if key not in matches or _match_rank(key[0], match) > _match_rank(key[0], matches[key]):
            matches[key] = match
    return matches


def _reject_reason(sibling: pd.Series, chosen: pd.Series) -> str:
    tier = chosen["active_tier"]
    if chosen.get("arm", _DEFAULT_ARM) == _DEFAULT_ARM and tier in (1, 2) and not sibling[f"is_tier{tier}"]:
        qed_min, sa_max = (STRICT_QED_MIN, STRICT_SA_MAX) if tier == 1 else (STANDARD_QED_MIN, STANDARD_SA_MAX)
        return f"Outside active tier {tier}, which requires QED > {qed_min:g} and SA < {sa_max:g}."
    if chosen["branch"] == "exploration":
        return "Another candidate was sampled during exploration."
    return "The chosen candidate ranked at least as high by rollout utility."


def _json_scalar(value):
    if pd.isna(value) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _waterfall(rf, raw: pd.DataFrame, contributions: np.ndarray, bias: float) -> dict:
    order = np.argsort(-np.abs(contributions), kind="stable")
    probability = _class_one_probability(rf, raw.fillna(_MISSING).to_numpy(dtype=np.float32))[0]
    np.testing.assert_allclose(bias + contributions.sum(), probability, rtol=1e-10, atol=1e-12)
    return {
        "bias": float(bias), "pred_prob": float(probability),
        "top_contributions": [
            {"feature": raw.columns[j], "value": _json_scalar(raw.iat[0, j]), "contribution": float(contributions[j])}
            for j in order[:8]
        ],
        "other_contribution": float(contributions[order[8:]].sum()),
    }


def extract_mcts_case_studies(
    proposals_df: pd.DataFrame, decisions_df: pd.DataFrame, traces_by_target: dict, out_dir: Path,
    rf_model_b: RandomForestClassifier, outcome_features: list[str], contribs_b: np.ndarray,
    bias_b: np.ndarray, active_catalog_csv: Path | None = None,
) -> list[dict[str, Any]]:
    """Choose up to four distinct target/isomer pairs with complete fragments and six valid alternatives.

    traces_by_target maps each target to its loader's traces_by_key. A non-strict analog needs
    catalog Tanimoto >= 0.85. Prefer one case per target, then fill open places with eligible molecules.
    Order rejected siblings by predicted docking affinity, breaking ties by proposal index.
    """
    if contribs_b.shape != (len(decisions_df), len(outcome_features)) or bias_b.shape != (len(decisions_df),):
        raise ValueError("Model B paths must match the rows of decisions_df and the ordered outcome features")
    affinity = pd.to_numeric(proposals_df["predicted_docking_affinity"], errors="coerce")
    valid = np.isfinite(affinity) & proposals_df["smiles"].fillna("").ne("") & ~proposals_df["is_selected"].astype(bool)
    if "status" in proposals_df:
        valid &= proposals_df["status"].eq("ok")
    rejected = proposals_df.loc[valid].drop_duplicates([*_BATCH, "cand_idx"]).groupby(_BATCH, sort=False)
    candidates = decisions_df.reset_index(drop=True)
    candidates = candidates[candidates["n_fragments"] >= 3].join(rejected.size().rename("n_rejected"), on=_BATCH)
    candidates = candidates[candidates["n_rejected"] >= 6].copy()
    arm = decisions_df["arm"].iat[0] if "arm" in decisions_df and len(decisions_df) else _DEFAULT_ARM
    matches = _active_matches(active_catalog_csv, arm)
    candidates["isomer"] = candidates["smiles"].fillna("").map(_isomeric_smiles)
    ranks = [_match_rank(t, matches.get((t, s), {})) for t, s in zip(candidates["target"], candidates["isomer"])]
    strict = candidates["is_strict_hit"].astype(bool)
    candidates["preferred"] = np.array([p for p, _ in ranks], dtype=bool) & (strict | candidates["target"].eq("parp1"))
    candidates["similarity"] = [s for _, s in ranks]
    candidates["strict_ds"] = candidates["real_ds"].where(strict)
    target_order = {"jak2": 0, "parp1": 1, "braf": 2, "5ht1b": 3}
    candidates["target_order"] = candidates["target"].map(target_order).fillna(len(target_order))
    ranked = candidates[(strict | candidates["similarity"].ge(0.85)) & candidates["isomer"].ne("")].sort_values(
        ["target_order", "preferred", "is_strict_hit", "strict_ds", "similarity", "real_ds"],
        ascending=[True, False, False, True, False, True], kind="stable",
    )

    traces_by_batch = {
        (target, trace["tree_id"], trace["batch_id"], trace["node_id"]): trace
        for target, traces in traces_by_target.items() for trace in traces.values()
        if trace.get("batch_id") is not None
    }
    raw = _feature_values(decisions_df, outcome_features)
    case_fields = [*_BATCH, "smiles", "real_ds", "real_qed", "real_sa", "is_strict_hit", "cur_step",
                   "search_epoch", "branch", "n_fragments"]
    sibling_fields = ["cand_idx", "smiles", "qed", "sa_raw", "predicted_docking_affinity", "is_tier1"]
    cases, seen_molecules, seen_targets = [], set(), set()
    for distinct_targets in (True, False):
        for pos, row in ranked.iterrows():
            if len(cases) == 4:
                break
            target = row["target"]
            identity = (target, row["isomer"])
            if identity in seen_molecules or (distinct_targets and target in seen_targets):
                continue
            batch = tuple(row[k] for k in _BATCH)
            trace = traces_by_batch.get(batch, {})
            sentence = trace.get("sentence") or row.get("sentence")
            tokens = trace.get("fragments") or _parse_brics_fragments(sentence if isinstance(sentence, str) else "")
            fragments = [{"fragment": token, "rdkit_smiles": _isomeric_smiles(_fragment_to_rdkit_smiles(token))}
                         for token in tokens]
            if len(fragments) != row["n_fragments"] or not all(f["rdkit_smiles"] for f in fragments):
                continue
            siblings = rejected.get_group(batch).sort_values(["predicted_docking_affinity", "cand_idx"])
            alternatives = [
                {**{k: _json_scalar(sibling[k]) for k in sibling_fields}, "reject_reason": _reject_reason(sibling, row)}
                for _, sibling in siblings.head(4).iterrows()
            ]
            cases.append({
                **{k: _json_scalar(row[k]) for k in case_fields},
                "case_type": "strict_hit" if row["is_strict_hit"] else "active_analog",
                "active_match": matches.get(identity), "fragments": fragments,
                "n_valid_rejected": len(siblings), "rejected_siblings": alternatives,
                "waterfall": _waterfall(rf_model_b, raw.iloc[[pos]], contribs_b[pos], bias_b[pos]),
            })
            seen_molecules.add(identity)
            seen_targets.add(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mcts_case_studies.json").write_text(json.dumps(cases, indent=2, allow_nan=False), encoding="utf-8")
    return cases


def run_tree_interpretability(
    runs_dir: Path, out_dir: Path, arm: str = _DEFAULT_ARM, seed: int = 42, active_catalog_csv: Path | None = None,
) -> dict[str, Any]:
    """Analyze proposal ledgers and score caches under runs_dir/arm/target/seedN/evaluation."""
    if active_catalog_csv is None:
        catalog = runs_dir.parent / "active_recovery_summary" / "top_active_analogs_catalog.csv"
        active_catalog_csv = catalog if catalog.is_file() else None
    elif not active_catalog_csv.is_file():
        raise FileNotFoundError(active_catalog_csv)
    proposals, decisions, traces = [], [], {}
    for target in BENCHMARK5_TARGETS:
        eval_dir = runs_dir / arm / target / f"seed{seed}" / "evaluation"
        if not eval_dir.is_dir():
            continue
        data = load_target_trace_data(eval_dir, target)
        proposals.append(data["proposals_df"])
        decisions.append(data["decisions_df"])
        traces[target] = data["traces_by_key"]
    if not decisions:
        raise FileNotFoundError(f"No evaluation directories for {arm}, seed {seed} under {runs_dir}")
    proposals_df = pd.concat(proposals, ignore_index=True)
    decisions_df = pd.concat(decisions, ignore_index=True).assign(arm=arm)
    fitted = fit_tree_explainers(proposals_df, decisions_df, out_dir)
    tier_index = pd.MultiIndex.from_product([[*traces, "global"], [1, 2, 3]], names=["target", "active_tier"])
    tier_summary = compute_tier_dynamics(decisions_df).set_index(tier_index.names).reindex(tier_index).reset_index()
    tier_summary["n_decisions"] = tier_summary["n_decisions"].fillna(0).astype(int)
    tier_summary.to_csv(out_dir / "tier_summary.csv", index=False)
    cases = extract_mcts_case_studies(proposals_df, decisions_df, traces, out_dir,
                                      **fitted, active_catalog_csv=active_catalog_csv)
    return {**fitted, "tier_summary": tier_summary, "case_studies": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain TraceMol branch selections and pre-docking strict-hit predictions.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Directory containing arm/target/seedN runs.")
    parser.add_argument("--out-dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--arm", default=_DEFAULT_ARM)
    parser.add_argument("--seed", type=int, default=42, help="Benchmark run seed.")
    parser.add_argument("--active-catalog-csv", type=Path, help="Active-recovery catalog for case-study matching.")
    args = parser.parse_args()
    result = run_tree_interpretability(args.runs_dir, args.out_dir, args.arm, args.seed, args.active_catalog_csv)
    print(f"Wrote tree explainers and {len(result['case_studies'])} eligible MCTS case studies to {args.out_dir}")


def compute_gate_and_dynamics_summaries(
    proposals_df: pd.DataFrame, decisions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pool evaluated decisions by epoch and step. The last step bucket includes all steps from six onward."""
    metrics = ["qed", "sa_raw", "predicted_docking_affinity", "predicted_p_top5", "mw", "is_tier1"]
    p = proposals_df[["target", "is_selected", *metrics]]
    gate = pd.concat([p, p.assign(target="global")]).groupby(["target", "is_selected"], as_index=False)[metrics].mean()

    def dynamics(bucket, bins, **metrics):
        groups = decisions_df.groupby(bucket)
        stats = groups.agg(**{name: (source, "mean") for name, source in metrics.items()}).reindex(bins)
        for name in stats.filter(like="_pct"):
            stats[name] *= 100
        stats.insert(0, "n_decisions", groups.size().reindex(bins, fill_value=0))
        return stats.reset_index()

    epoch = dynamics("search_epoch", range(5), strict_hit_pct="is_strict_hit", std_hit_pct="is_std_hit",
                     mean_ds="real_ds", mean_qed="real_qed", mean_sa="real_sa", tier1_rate_pct="is_tier1")
    depth = dynamics(decisions_df.cur_step.clip(upper=6), range(1, 7), mean_penalty_scale="penalty_scale",
                     mean_prefix_ha="prefix_heavy_atoms", strict_hit_pct="is_strict_hit", mean_ds="real_ds",
                     mean_qed="real_qed", mean_mw="mw")
    return gate, epoch, depth


def compute_tier_dynamics(decisions_df: pd.DataFrame) -> pd.DataFrame:
    d = decisions_df[["target", "active_tier", "is_strict_hit", "is_std_hit", "real_ds", "real_qed", "real_sa"]]
    pooled = pd.concat([d, d.assign(target="global")])
    tier_df = pooled.groupby(["target", "active_tier"], as_index=False).agg(
        n_decisions=("active_tier", "size"),
        strict_hit_pct=("is_strict_hit", "mean"), std_hit_pct=("is_std_hit", "mean"),
        mean_ds=("real_ds", "mean"), mean_qed=("real_qed", "mean"), mean_sa=("real_sa", "mean"),
    )
    tier_df[["strict_hit_pct", "std_hit_pct"]] *= 100
    return tier_df


def compute_fragment_enrichment(
    decisions_df: pd.DataFrame, traces_by_key: dict, scores_by_key: dict, target: str, min_count: int = 15,
) -> pd.DataFrame:
    """Test fragment presence once per traced molecule, including terminal scores, against the traced pool."""
    rows = ((set(traces_by_key[key]["fragments"]), r["docking_affinity"], r["qed"], r["sa_raw"])
            for key, r in scores_by_key.items() if key in traces_by_key)
    pool = pd.DataFrame(rows, columns=["raw_fragment", "ds", "qed", "sa"])
    pool["hit"] = (pool.ds < BENCHMARK5_ACTIVE_MEDIANS[target]) & (pool.qed > STRICT_QED_MIN) & (pool.sa < STRICT_SA_MAX)
    total, hits = len(pool), int(pool.hit.sum())
    groups = pool.explode("raw_fragment").groupby("raw_fragment")
    out = groups.agg(count=("hit", "size"), strict_hit_count=("hit", "sum"), mean_ds=("ds", "mean"),
                     mean_qed=("qed", "mean"), mean_sa=("sa", "mean"))
    out = out.loc[out["count"] >= min_count].copy()
    rate = out.strict_hit_count / out["count"]
    out["strict_hit_rate_pct"] = 100 * rate
    out["enrichment_lift"] = rate / (hits / total) if hits else math.nan
    out["fisher_p"] = [fisher_exact([[h, n - h], [hits - h, total - n - hits + h]], alternative="greater")[1]
                       for n, h in zip(out["count"], out.strict_hit_count)]
    out["rdkit_smiles"] = out.index.map(_fragment_to_rdkit_smiles)
    out["target"] = target
    return out.reset_index().sort_values(["enrichment_lift", "count", "raw_fragment"], ascending=[False, False, True],
                                         ignore_index=True)


if __name__ == "__main__":
    main()
