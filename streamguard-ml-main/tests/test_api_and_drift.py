from fastapi.testclient import TestClient
import pytest

from streamguard.config import settings
from streamguard.data.generator import generate_transaction_stream
from streamguard.features.streaming import StreamingFeatureAggregator
from streamguard.monitoring.drift import DriftMonitor
from streamguard.serving.app import app
from streamguard.training.train import train_and_export


def test_scoring_api_and_drift_detection(tmp_path, monkeypatch):
    # Train temporary artifacts in tmp_path
    events = generate_transaction_stream(num_events=700, fraud_rate=0.06, seed=21)
    df = StreamingFeatureAggregator.compute_offline_features(events)

    champ_path = tmp_path / "champion.onnx"
    shadow_path = tmp_path / "shadow.onnx"
    baseline_path = tmp_path / "baseline.json"
    meta_path = tmp_path / "meta.json"

    train_and_export(
        df,
        champion_path=champ_path,
        shadow_path=shadow_path,
        baseline_path=baseline_path,
        metadata_path=meta_path,
    )

    monkeypatch.setattr(settings, "champion_model_path", champ_path)
    monkeypatch.setattr(settings, "shadow_model_path", shadow_path)
    monkeypatch.setattr(settings, "baseline_stats_path", baseline_path)
    monkeypatch.setattr(settings, "model_metadata_path", meta_path)

    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["model_loaded"] == "True"

        payload = {
            "transaction_id": "tx_api_1",
            "user_id": "user_0001",
            "merchant_id": "merch_0005",
            "merchant_category": "electronics",
            "amount": 125.50,
            "country": "US",
            "device_id": "dev_0001_a",
        }
        score_res = client.post("/v1/score", json=payload)
        assert score_res.status_code == 200
        body = score_res.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["shadow_probability"] is not None
        assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}

        drift_res = client.get("/v1/drift")
        assert drift_res.status_code == 200

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "streamguard_scoring_latency_seconds" in metrics_res.text

    # Verify DriftMonitor flags drifted stream
    monitor = DriftMonitor.from_file(baseline_path)
    drifted_events = generate_transaction_stream(num_events=400, fraud_rate=0.05, drift_mode=True, seed=99)
    drifted_df = StreamingFeatureAggregator.compute_offline_features(drifted_events)
    drifted_records = drifted_df.to_dict(orient="records")
    report = monitor.evaluate(drifted_records)
    assert report.overall_status in {"WARNING", "CRITICAL"}
    assert "amount" in report.drifted_features
