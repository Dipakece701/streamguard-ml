import numpy as np
import pytest

from streamguard.data.generator import generate_transaction_stream
from streamguard.features.streaming import StreamingFeatureAggregator
from streamguard.schemas import FeatureVector
from streamguard.serving.model_loader import ONNXFraudModel
from streamguard.training.train import train_and_export


def test_train_and_onnx_export(tmp_path):
    events = generate_transaction_stream(num_events=800, fraud_rate=0.06, seed=11)
    df = StreamingFeatureAggregator.compute_offline_features(events)

    champ_path = tmp_path / "champion.onnx"
    shadow_path = tmp_path / "shadow.onnx"
    baseline_path = tmp_path / "baseline.json"
    meta_path = tmp_path / "meta.json"

    metrics = train_and_export(
        df,
        champion_path=champ_path,
        shadow_path=shadow_path,
        baseline_path=baseline_path,
        metadata_path=meta_path,
    )

    assert champ_path.exists()
    assert shadow_path.exists()
    assert baseline_path.exists()
    assert metrics["roc_auc"] > 0.75

    onnx_model = ONNXFraudModel(champ_path)
    sample_X = df[FeatureVector.feature_names()].iloc[:10].astype(np.float32).to_numpy()
    probs = onnx_model.predict_proba(sample_X)
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
