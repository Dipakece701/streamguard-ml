from collections import deque
from contextlib import asynccontextmanager
import json
import time
from typing import Deque, Dict, Optional
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from streamguard.config import settings
from streamguard.features.store import InMemoryOnlineStore, OnlineFeatureStore, RedisOnlineStore
from streamguard.features.streaming import StreamingFeatureAggregator
from streamguard.monitoring.drift import DriftMonitor
from streamguard.schemas import DriftReport, PredictionResponse, TransactionEvent
from streamguard.serving.model_loader import ModelRouter, ONNXFraudModel

# Prometheus instrumentation
SCORING_LATENCY = Histogram(
    "streamguard_scoring_latency_seconds",
    "End-to-end fraud scoring latency (feature aggregation + ONNX inference)",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
DECISIONS_TOTAL = Counter(
    "streamguard_decisions_total",
    "Total fraud scoring decisions by outcome",
    ["decision", "model_version"],
)
SHADOW_DIVERGENCE = Histogram(
    "streamguard_shadow_probability_diff",
    "Absolute probability difference between champion and shadow models",
    buckets=(0.01, 0.05, 0.1, 0.2, 0.5),
)


class AppState:
    online_store: OnlineFeatureStore
    aggregator: StreamingFeatureAggregator
    router: Optional[ModelRouter] = None
    drift_monitor: Optional[DriftMonitor] = None
    live_feature_buffer: Deque[Dict[str, float]] = deque(maxlen=2000)


state = AppState()


def _init_components() -> None:
    if settings.mode == "distributed":
        state.online_store = RedisOnlineStore(settings.redis_url, settings.feature_ttl_seconds)
    else:
        state.online_store = InMemoryOnlineStore()

    state.aggregator = StreamingFeatureAggregator(state.online_store)

    if settings.champion_model_path.exists():
        meta = {}
        if settings.model_metadata_path.exists():
            meta = json.loads(settings.model_metadata_path.read_text(encoding="utf-8"))

        champion = ONNXFraudModel(
            settings.champion_model_path,
            version=meta.get("model_version", "lgbm-onnx-v1.0"),
        )
        shadow = None
        if settings.shadow_mode_enabled and settings.shadow_model_path.exists():
            shadow = ONNXFraudModel(
                settings.shadow_model_path,
                version=meta.get("shadow_version", "lgbm-onnx-v1.1-shadow"),
            )
        state.router = ModelRouter(champion=champion, shadow=shadow)

    if settings.baseline_stats_path.exists():
        state.drift_monitor = DriftMonitor.from_file(
            settings.baseline_stats_path,
            psi_warning=settings.psi_warning_threshold,
            psi_critical=settings.psi_critical_threshold,
            ks_alpha=settings.ks_alpha,
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    _init_components()
    yield


app = FastAPI(
    title="StreamGuard ML — Real-Time Fraud Scoring & Feature Store",
    version="0.1.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


def _decide(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "BLOCK"
    if prob >= threshold * 0.65:
        return "REVIEW"
    return "APPROVE"


@app.get("/health")
async def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "mode": settings.mode,
        "model_loaded": str(state.router is not None),
    }


@app.post("/v1/ingest")
async def ingest_event(event: TransactionEvent) -> Dict[str, str]:
    """Update online sliding-window feature store without running scoring."""
    await state.aggregator.process_event(event)
    return {"status": "ingested", "transaction_id": event.transaction_id}


@app.post("/v1/score", response_model=PredictionResponse)
async def score_transaction(event: TransactionEvent) -> PredictionResponse:
    """Compute real-time streaming features, score via ONNX, and record telemetry."""
    if state.router is None:
        raise HTTPException(status_code=503, detail="Champion ONNX model is not loaded.")

    t0 = time.perf_counter()
    features = await state.aggregator.process_event(event)
    feature_row = features.to_model_array()

    champ_prob, shadow_prob = state.router.score(feature_row)
    decision = _decide(champ_prob, settings.fraud_threshold)
    elapsed_s = time.perf_counter() - t0

    SCORING_LATENCY.observe(elapsed_s)
    DECISIONS_TOTAL.labels(decision=decision, model_version=state.router.champion.version).inc()
    if shadow_prob is not None:
        SHADOW_DIVERGENCE.observe(abs(champ_prob - shadow_prob))

    state.live_feature_buffer.append(
        {name: float(getattr(features, name)) for name in features.feature_names()}
    )

    return PredictionResponse(
        transaction_id=event.transaction_id,
        user_id=event.user_id,
        fraud_probability=round(champ_prob, 6),
        decision=decision,
        model_version=state.router.champion.version,
        shadow_probability=round(shadow_prob, 6) if shadow_prob is not None else None,
        latency_ms=round(elapsed_s * 1000.0, 3),
        features=features,
    )


@app.get("/v1/drift", response_model=DriftReport)
async def get_drift_report() -> DriftReport:
    """Evaluate PSI and KS drift across recent live scoring traffic."""
    if state.drift_monitor is None:
        raise HTTPException(status_code=503, detail="Baseline drift statistics not loaded.")
    return state.drift_monitor.evaluate(list(state.live_feature_buffer))


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
