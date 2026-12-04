from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration supporting both local dev and production Kafka/Redis modes."""

    model_config = SettingsConfigDict(env_prefix="STREAMGUARD_", env_file=".env", extra="ignore")

    # Execution mode: "local" (in-memory/SQLite) or "distributed" (Kafka + Redis)
    mode: Literal["local", "distributed"] = "local"

    # Paths
    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")
    champion_model_path: Path = Path("artifacts/champion_model.onnx")
    shadow_model_path: Path = Path("artifacts/shadow_model.onnx")
    baseline_stats_path: Path = Path("artifacts/baseline_stats.json")
    model_metadata_path: Path = Path("artifacts/model_metadata.json")

    # Kafka / Redpanda settings (distributed mode)
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_transactions: str = "transactions.raw"
    kafka_consumer_group: str = "streamguard-feature-aggregator"

    # Redis Online Feature Store settings (distributed mode)
    redis_url: str = "redis://localhost:6379/0"
    feature_ttl_seconds: int = 86400  # 24 hours

    # Scoring & Decisioning
    fraud_threshold: float = 0.65
    shadow_mode_enabled: bool = True

    # Drift Detection
    psi_warning_threshold: float = 0.10
    psi_critical_threshold: float = 0.25
    ks_alpha: float = 0.01


settings = Settings()
