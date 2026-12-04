# StreamGuard ML — Real-Time Streaming Fraud Detection & Feature Store Pipeline

Production-grade real-time ML scoring pipeline combining **stateful sliding-window streaming feature engineering**, **online/offline feature store parity**, **LightGBM → ONNX Runtime inference**, **champion/shadow model routing**, **Prometheus telemetry**, and **PSI/KS drift detection**.

## Architecture

```mermaid
flowchart LR
    K[Kafka / Redpanda Stream] --> AGG[Streaming Feature Aggregator]
    AGG <--> OS[(Online Feature Store<br/>Redis / In-Memory)]
    K --> OFS[(Offline Feature Store<br/>Point-in-Time Parquet/CSV)]
    OFS --> TR[LightGBM Training &<br/>ONNX Export]
    TR --> REG[Champion & Shadow<br/>ONNX Models]
    AGG --> API[FastAPI Scoring Service<br/>ONNX Runtime]
    REG --> API
    API --> PROM[Prometheus /metrics<br/>& Grafana]
    API --> DRIFT[PSI & KS Drift Monitor<br/>/v1/drift]
```

## Key Engineering Highlights
- **Zero Training-Serving Skew:** `StreamingFeatureAggregator.compute_features` is a single deterministic function shared by both real-time online updates (`process_event`) and offline point-in-time backfills (`compute_offline_features`), verified by automated parity tests.
- **Sliding-Window Streaming Features:** Computes 15 real-time behavioral and velocity features across `1m`, `15m`, `1h`, and `24h` windows (`tx_count_1m`, `tx_count_1h`, `amount_sum_1h`, `amount_zscore`, `distinct_merchants_1h`, `is_new_device`, `is_cross_border`, `velocity_ratio_1m_1h`).
- **Sub-2ms p99 ONNX Inference:** Exports LightGBM models to ONNX (`onnxmltools`) and runs single-threaded intra-op `InferenceSession` for deterministic low-latency micro-batch=1 scoring.
- **Champion / Shadow Routing:** Scores live traffic with the champion ONNX model while running non-blocking shadow inference and logging probability divergence to Prometheus.
- **Automated Drift Detection:** Computes Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) tests against training baseline quantiles (`/v1/drift`).

## Project Structure
```text
├── docker-compose.yml              # Redpanda (Kafka), Redis, Scoring API, Prometheus, Grafana
├── Dockerfile
├── monitoring/prometheus.yml
├── scripts/run_e2e.py              # End-to-end training, ONNX export, latency benchmark & drift check
├── src/streamguard/
│   ├── config.py                   # Pydantic settings (local & distributed modes)
│   ├── schemas.py                  # Typed event, feature, prediction, and drift schemas
│   ├── data/generator.py           # Synthetic payment stream with velocity & ATO fraud + drift mode
│   ├── features/
│   │   ├── store.py                # OnlineFeatureStore (InMemory & Redis) + OfflineFeatureStore
│   │   └── streaming.py            # Stateful sliding-window aggregator + aiokafka consumer
│   ├── training/train.py           # Time-ordered split, LightGBM training, ONNX export, baseline stats
│   ├── serving/
│   │   ├── model_loader.py         # ONNX Runtime wrapper + Champion/Shadow ModelRouter
│   │   └── app.py                  # FastAPI /v1/score, /v1/ingest, /v1/drift, /metrics, /health
│   └── monitoring/drift.py         # PSI & KS drift detector
└── tests/                          # Pytest suite (parity, ONNX export, API, drift)
```

## Quick Start (Local Mode)

1. **Create virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip.exe install -r requirements.txt
   ```

2. **Run unit & integration tests:**
   ```powershell
   .venv\Scripts\pytest.exe -v
   ```

3. **Run the end-to-end pipeline & latency benchmark:**
   ```powershell
   $env:PYTHONPATH="src"
   .venv\Scripts\python.exe scripts\run_e2e.py
   ```

4. **Start the FastAPI scoring service:**
   ```powershell
   $env:PYTHONPATH="src"
   .venv\Scripts\uvicorn.exe streamguard.serving.app:app --host 0.0.0.0 --port 8000
   ```

## Production Topology (Docker Compose)
```bash
docker compose up --build
```
Starts Redpanda (Kafka-compatible broker on `:9092`), Redis Online Feature Store (`:6379`), FastAPI Scoring Service (`:8000`), Prometheus (`:9090`), and Grafana (`:3000`).

## Observed Local Benchmark (`scripts/run_e2e.py`)
- **Dataset:** 6,000 time-ordered historical transactions (4,800 train / 1,200 validation)
- **End-to-End Scoring Latency (1,000 live events, Feature Aggregation + Champion & Shadow ONNX):**
  - `p50`: **0.089 ms**
  - `p95`: **0.122 ms**
  - `p99`: **1.314 ms**

