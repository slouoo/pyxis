"""Part I-3: Transformed ExtraTrees Surrogate (Quantile Regression + Top-5% Binary Classifier).

Prevents mean-regression collapse on novel OOD scaffolds by supporting four inference modes:
  1. "mean":                Original ExtraTreesRegressor mean prediction (v1 baseline).
  2. "quantile":            Optimistic lower-quantile across the 128 trees (Quantile Regression Forest;
                            more negative DS = stronger predicted binding potential).
  3. "top5_classifier":     ExtraTreesClassifier predicting P(Top-5% high-affinity active), mapped
                            to an effective docking-score scale for MCTS utility selection.
  4. "hybrid_quantile_top5": Combines optimistic lower-quantile DS with calibrated P(Top-5%) boost,
                            preserving continuous ranking while protecting high-upside OOD hits.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold

RDLogger.DisableLog("rdApp.*")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True, useBondTypes=True, countSimulation=False
)


def _get_sa_score(mol) -> float:
    try:
        from pyxis.docking import sascorer
    except ImportError:
        from rdkit.Contrib.SA_Score import sascorer

    return float(sascorer.calculateScore(mol))


def featurize_smiles_2057(smiles: str | None) -> tuple[dict[str, Any], np.ndarray | None]:
    """Exact 2057-dim R1 feature contract: 2048 Morgan (r=2, chiral) + 9 RDKit descriptors."""
    if not smiles or not isinstance(smiles, str):
        return {"status": "invalid", "canonical": None, "qed": None, "sa_raw": None}, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return {"status": "invalid", "canonical": None, "qed": None, "sa_raw": None}, None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    p = QED.properties(mol)
    q = float(QED.qed(mol, qedProperties=p))
    sa = _get_sa_score(mol)
    props = np.asarray([p.MW, p.ALOGP, p.HBA, p.HBD, p.PSA, p.ROTB, p.AROM, q, sa], dtype=np.float64)
    if not np.isfinite(props).all():
        return {"status": "invalid", "canonical": None, "qed": None, "sa_raw": None}, None
    bits = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_MORGAN.GetFingerprint(mol), bits)
    x = np.empty(2057, dtype=np.float32)
    x[:2048] = bits
    x[2048:] = props
    return {"status": "ok", "canonical": canonical, "qed": q, "sa_raw": sa}, x


class TransformedExtraTreesSurrogate:
    """Wrapper unifying Mean, Quantile, Top-5% Binary Classifier, and Hybrid ExtraTrees predictors."""

    def __init__(
        self,
        mode: str = "hybrid_quantile_top5",
        quantile: float = 0.10,
        top_pct: float = 5.0,
        cls_boost_kcal: float = 1.8,
        n_estimators: int = 128,
        max_depth: int = 20,
        min_samples_leaf: int = 2,
        max_features: float = 0.3,
        random_state: int = 0,
    ) -> None:
        if mode not in ("mean", "quantile", "top5_classifier", "hybrid_quantile_top5"):
            raise ValueError(f"Unsupported surrogate mode: {mode}")
        self.mode = mode
        self.quantile = float(quantile)
        self.top_pct = float(top_pct)
        self.cls_boost_kcal = float(cls_boost_kcal)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = float(max_features)
        self.random_state = int(random_state)

        self.regressor: ExtraTreesRegressor | None = None
        self.classifier: ExtraTreesClassifier | None = None
        self.top_threshold_ds: float = -10.0
        self.y_median: float = -8.5
        self.y_p05: float = -11.0
        self.y_p95: float = -6.0
        self.cv_metrics: dict[str, Any] = {}
        self.last_batch_stats: dict[str, Any] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, run_cv: bool = True) -> dict[str, Any]:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        if len(y) < 10:
            raise ValueError(f"Need at least 10 training samples, got {len(y)}")

        self.y_median = float(np.median(y))
        self.y_p05 = float(np.percentile(y, 5))
        self.y_p95 = float(np.percentile(y, 95))

        # Determine binary Top-k% active threshold (ensure >= 15 positives when dataset is small)
        pct_thresh = float(np.percentile(y, self.top_pct))
        if int((y <= pct_thresh).sum()) < min(15, max(3, len(y) // 5)):
            pct_thresh = float(np.sort(y)[min(15, max(3, len(y) // 5)) - 1])
        self.top_threshold_ds = pct_thresh
        y_bin = (y <= self.top_threshold_ds).astype(np.int32)

        self.regressor = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.regressor.fit(X, y)

        self.classifier = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.classifier.fit(X, y_bin)

        self.cv_metrics = {
            "n_samples": int(len(y)),
            "top_pct": self.top_pct,
            "top_threshold_ds": self.top_threshold_ds,
            "n_positives": int(y_bin.sum()),
        }
        if run_cv and len(y) >= 40 and int(y_bin.sum()) >= 5:
            self.cv_metrics.update(self._evaluate_5fold_cv(X, y, y_bin))
        return self.cv_metrics

    def _evaluate_5fold_cv(self, X: np.ndarray, y: np.ndarray, y_bin: np.ndarray) -> dict[str, Any]:
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        oof_mean = np.zeros(len(y), dtype=np.float64)
        oof_q10 = np.zeros(len(y), dtype=np.float64)
        oof_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in kf.split(X):
            reg = ExtraTreesRegressor(
                n_estimators=64, max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, random_state=self.random_state, n_jobs=1,
            ).fit(X[tr], y[tr])
            tree_p = np.asarray([t.predict(X[va]) for t in reg.estimators_], dtype=np.float64)
            oof_mean[va] = tree_p.mean(axis=0)
            oof_q10[va] = np.quantile(tree_p, self.quantile, axis=0)

            cls = ExtraTreesClassifier(
                n_estimators=64, max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, class_weight="balanced", random_state=self.random_state, n_jobs=1,
            ).fit(X[tr], y_bin[tr])
            oof_prob[va] = cls.predict_proba(X[va])[:, 1]

        oof_hybrid = oof_q10 - self.cls_boost_kcal * oof_prob
        k_top = max(1, int(math.ceil(len(y) * (self.top_pct / 100.0))))
        true_top = set(np.argsort(y)[:k_top].tolist())

        def recall_at_k(score_lower_is_better: np.ndarray) -> float:
            pred_top = set(np.argsort(score_lower_is_better)[:k_top].tolist())
            return float(len(pred_top & true_top) / len(true_top))

        return {
            "cv_mean_mae": float(mean_absolute_error(y, oof_mean)),
            "cv_top5_roc_auc_mean_reg": float(roc_auc_score(y_bin, -oof_mean)),
            "cv_top5_roc_auc_quantile": float(roc_auc_score(y_bin, -oof_q10)),
            "cv_top5_roc_auc_classifier": float(roc_auc_score(y_bin, oof_prob)),
            "cv_top5_roc_auc_hybrid": float(roc_auc_score(y_bin, -oof_hybrid)),
            "cv_top5_pr_auc_classifier": float(average_precision_score(y_bin, oof_prob)),
            "cv_recall_at_5pct_mean": recall_at_k(oof_mean),
            "cv_recall_at_5pct_quantile": recall_at_k(oof_q10),
            "cv_recall_at_5pct_classifier": recall_at_k(-oof_prob),
            "cv_recall_at_5pct_hybrid": recall_at_k(oof_hybrid),
        }

    def predict_arrays(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        assert self.regressor is not None and self.classifier is not None
        tree_preds = np.asarray([t.predict(X) for t in self.regressor.estimators_], dtype=np.float64)
        mean_ds = tree_preds.mean(axis=0)
        std_ds = tree_preds.std(axis=0)
        q_ds = np.quantile(tree_preds, self.quantile, axis=0)
        p_top5 = self.classifier.predict_proba(X)[:, 1]

        if self.mode == "mean":
            eff_ds = mean_ds
        elif self.mode == "quantile":
            eff_ds = q_ds
        elif self.mode == "top5_classifier":
            # Map P(Top-5%) in [0,1] linearly onto [y_p95, y_p05 - 1.5] so utility formula remains calibrated
            eff_ds = self.y_p95 + p_top5 * ((self.y_p05 - 1.5) - self.y_p95)
        else:  # hybrid_quantile_top5
            eff_ds = q_ds - self.cls_boost_kcal * p_top5

        return {
            "effective_ds": eff_ds,
            "mean_ds": mean_ds,
            "quantile_ds": q_ds,
            "std_ds": std_ds,
            "p_top5": p_top5,
        }

    def predict_candidates(self, smiles: list[str | None]) -> list[dict[str, Any]]:
        start = time.perf_counter()
        rows: list[dict[str, Any]] = []
        xs: list[np.ndarray] = []
        idxs: list[int] = []
        for i, smi in enumerate(smiles):
            md, x = featurize_smiles_2057(smi)
            rows.append(md)
            if x is not None:
                xs.append(x)
                idxs.append(i)
        if xs:
            preds = self.predict_arrays(np.asarray(xs, dtype=np.float32))
            for local_i, row_i in enumerate(idxs):
                rows[row_i]["predicted_docking_affinity"] = float(preds["effective_ds"][local_i])
                rows[row_i]["predicted_mean_ds"] = float(preds["mean_ds"][local_i])
                rows[row_i]["predicted_quantile_ds"] = float(preds["quantile_ds"][local_i])
                rows[row_i]["predicted_std_ds"] = float(preds["std_ds"][local_i])
                rows[row_i]["predicted_p_top5"] = float(preds["p_top5"][local_i])
        for row in rows:
            if row["status"] == "invalid":
                row["predicted_docking_affinity"] = None
        self.last_batch_stats = {
            "prediction_seconds": time.perf_counter() - start,
            "mode": self.mode,
            "proposals": len(rows),
            "valid": len(idxs),
            "invalid": len(rows) - len(idxs),
        }
        return rows

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path, override_mode: str | None = None) -> "TransformedExtraTreesSurrogate":
        obj: TransformedExtraTreesSurrogate = joblib.load(path)
        if override_mode is not None:
            obj.mode = override_mode
        return obj


def train_surrogate_from_training_scores(
    training_scores_jsonl: Path,
    output_path: Path,
    mode: str = "hybrid_quantile_top5",
    quantile: float = 0.10,
    top_pct: float = 5.0,
    cls_boost_kcal: float = 1.8,
) -> tuple[TransformedExtraTreesSurrogate, dict[str, Any]]:
    """Build X (2057-dim), y (docking_affinity) from a pool's 512-group training scores.jsonl and fit."""
    seen: dict[str, float] = {}
    with training_scores_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            smi = r.get("smiles")
            ds = r.get("docking_affinity")
            if smi and ds is not None and math.isfinite(float(ds)) and smi not in seen:
                seen[smi] = float(ds)

    X_rows, y_rows = [], []
    for smi, ds in seen.items():
        md, x = featurize_smiles_2057(smi)
        if md["status"] == "ok" and x is not None:
            X_rows.append(x)
            y_rows.append(ds)

    surrogate = TransformedExtraTreesSurrogate(
        mode=mode, quantile=quantile, top_pct=top_pct, cls_boost_kcal=cls_boost_kcal
    )
    metrics = surrogate.fit(np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.float64), run_cv=True)
    surrogate.save(output_path)
    (output_path.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return surrogate, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train transformed ExtraTrees surrogate from training scores.jsonl.")
    parser.add_argument("--scores-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="hybrid_quantile_top5", choices=["mean", "quantile", "top5_classifier", "hybrid_quantile_top5"])
    parser.add_argument("--quantile", type=float, default=0.10)
    parser.add_argument("--top-pct", type=float, default=5.0)
    args = parser.parse_args()
    _, metrics = train_surrogate_from_training_scores(
        args.scores_jsonl, args.output, mode=args.mode, quantile=args.quantile, top_pct=args.top_pct
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()


HybridDockingSurrogate = TransformedExtraTreesSurrogate
