import json
from pathlib import Path
from typing import Any, Dict, Tuple
import lightgbm as lgb
import numpy as np
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from streamguard.config import settings
from streamguard.schemas import FeatureVector


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid[-1]) if len(valid) > 0 else 0.0


def _export_lgbm_to_onnx(model: lgb.LGBMClassifier, num_features: int, output_path: Path) -> None:
    initial_type = [("float_input", FloatTensorType([None, num_features]))]
    onnx_model = onnxmltools.convert_lightgbm(
        model,
        initial_types=initial_type,
        target_opset=15,
        zipmap=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def compute_baseline_stats(df: pd.DataFrame, feature_names: list[str], max_samples: int = 2000) -> Dict[str, Any]:
    """Store quantile bin edges, expected proportions, and reference samples for PSI/KS drift."""
    stats: Dict[str, Any] = {}
    sample_df = df.tail(max_samples)
    for col in feature_names:
        values = sample_df[col].astype(float).to_numpy()
        # 10-bin quantile edges; deduplicate to handle sparse/binary features cleanly
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
        if len(edges) < 2:
            edges = np.array([float(values.min()) - 1e-6, float(values.max()) + 1e-6])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
        counts, _ = np.histogram(values, bins=edges)
        proportions = np.clip(counts / max(len(values), 1), 1e-6, None)
        stats[col] = {
            "bin_edges": [None if np.isinf(x) and x < 0 else ("inf" if np.isinf(x) else float(x)) for x in edges],
            "expected_proportions": proportions.tolist(),
            "reference_sample": values[:500].tolist(),
        }
    return stats


def train_and_export(
    df: pd.DataFrame,
    champion_path: Path | None = None,
    shadow_path: Path | None = None,
    baseline_path: Path | None = None,
    metadata_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Train champion & shadow LightGBM fraud models with a strict time-ordered split,
    export both to ONNX, and save baseline feature statistics for drift monitoring.
    """
    champion_path = champion_path or settings.champion_model_path
    shadow_path = shadow_path or settings.shadow_model_path
    baseline_path = baseline_path or settings.baseline_stats_path
    metadata_path = metadata_path or settings.model_metadata_path

    feature_names = FeatureVector.feature_names()
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)

    split_idx = int(len(df_sorted) * 0.8)
    train_df = df_sorted.iloc[:split_idx]
    val_df = df_sorted.iloc[split_idx:]

    X_train = train_df[feature_names].astype(np.float32).to_numpy()
    y_train = train_df["is_fraud"].astype(int).to_numpy()
    X_val = val_df[feature_names].astype(np.float32).to_numpy()
    y_val = val_df["is_fraud"].astype(int).to_numpy()

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    champion = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1,
    )
    champion.fit(X_train, y_train)

    # Shadow challenger model with different capacity/regularization
    shadow = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=63,
        reg_alpha=0.5,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=99,
        verbose=-1,
    )
    shadow.fit(X_train, y_train)

    val_probs = champion.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= settings.fraud_threshold).astype(int)

    metrics = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "fraud_rate_val": float(y_val.mean()),
        "pr_auc": round(float(average_precision_score(y_val, val_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
        "f1_at_threshold": round(float(f1_score(y_val, val_preds, zero_division=0)), 4),
        "recall_at_1pct_fpr": round(_recall_at_fpr(y_val, val_probs, max_fpr=0.01), 4),
        "model_version": "lgbm-onnx-v1.0",
        "shadow_version": "lgbm-onnx-v1.1-shadow",
        "feature_names": feature_names,
    }

    _export_lgbm_to_onnx(champion, len(feature_names), champion_path)
    _export_lgbm_to_onnx(shadow, len(feature_names), shadow_path)

    baseline_stats = compute_baseline_stats(train_df, feature_names)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(baseline_stats, indent=2), encoding="utf-8")

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics
