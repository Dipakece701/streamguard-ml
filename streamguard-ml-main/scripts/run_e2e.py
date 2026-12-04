"""End-to-end pipeline runner: generate data -> backfill offline features -> train & export ONNX -> benchmark live scoring & drift."""

import asyncio
import json
import time
import numpy as np

from streamguard.config import settings
from streamguard.data.generator import generate_transaction_stream
from streamguard.features.store import InMemoryOnlineStore, OfflineFeatureStore
from streamguard.features.streaming import StreamingFeatureAggregator
from streamguard.monitoring.drift import DriftMonitor
from streamguard.serving.model_loader import ModelRouter, ONNXFraudModel
from streamguard.training.train import train_and_export


async def main() -> None:
    print("1. Generating synthetic historical transaction stream (6,000 events)...")
    hist_events = generate_transaction_stream(num_events=6000, fraud_rate=0.04, drift_mode=False, seed=42)

    print("2. Computing point-in-time offline features...")
    offline_df = StreamingFeatureAggregator.compute_offline_features(hist_events)
    offline_store = OfflineFeatureStore(settings.data_dir)
    dataset_path = offline_store.write_features(offline_df, "training_features.csv")
    print(f"   Saved {len(offline_df)} feature rows to {dataset_path}")

    print("3. Training LightGBM champion & shadow models and exporting to ONNX...")
    metrics = train_and_export(offline_df)
    print(f"   Validation Metrics: {json.dumps(metrics, indent=2)}")

    print("4. Benchmarking real-time streaming feature aggregation + ONNX inference (1,000 live events)...")
    online_store = InMemoryOnlineStore()
    aggregator = StreamingFeatureAggregator(online_store)
    champion = ONNXFraudModel(settings.champion_model_path, version=metrics["model_version"])
    shadow = ONNXFraudModel(settings.shadow_model_path, version=metrics["shadow_version"])
    router = ModelRouter(champion=champion, shadow=shadow)

    live_events = generate_transaction_stream(num_events=1000, fraud_rate=0.04, drift_mode=False, seed=101)
    latencies_ms = []
    live_feature_records = []

    for ev in live_events:
        t0 = time.perf_counter()
        fv = await aggregator.process_event(ev)
        _, _ = router.score(fv.to_model_array())
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        live_feature_records.append({k: float(getattr(fv, k)) for k in fv.feature_names()})

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    p99 = float(np.percentile(latencies_ms, 99))
    print(f"   End-to-End Latency (Feature Store + Champion/Shadow ONNX): p50={p50:.3f}ms | p95={p95:.3f}ms | p99={p99:.3f}ms")

    print("5. Evaluating drift on clean vs drifted traffic...")
    monitor = DriftMonitor.from_file(settings.baseline_stats_path)
    clean_report = monitor.evaluate(live_feature_records)
    print(f"   Clean stream drift status: {clean_report.overall_status} (drifted={clean_report.drifted_features})")

    drifted_events = generate_transaction_stream(num_events=600, fraud_rate=0.04, drift_mode=True, seed=202)
    drifted_records = []
    for ev in drifted_events:
        fv = await aggregator.process_event(ev)
        drifted_records.append({k: float(getattr(fv, k)) for k in fv.feature_names()})

    drift_report = monitor.evaluate(drifted_records)
    print(f"   Drifted stream status: {drift_report.overall_status} (drifted={drift_report.drifted_features})")


if __name__ == "__main__":
    asyncio.run(main())
