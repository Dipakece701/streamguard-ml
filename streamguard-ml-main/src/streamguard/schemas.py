from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class TransactionEvent(BaseModel):
    """Raw incoming payment transaction event."""

    transaction_id: str
    user_id: str
    merchant_id: str
    merchant_category: str
    amount: float = Field(gt=0)
    currency: str = "USD"
    country: str = "US"
    device_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_fraud: Optional[int] = None  # Populated in offline/labeled streams


class FeatureVector(BaseModel):
    """Computed real-time + entity features used for model inference."""

    user_id: str
    amount: float
    tx_count_1m: int
    tx_count_15m: int
    tx_count_1h: int
    tx_count_24h: int
    amount_sum_1h: float
    amount_mean_24h: float
    amount_std_24h: float
    amount_zscore: float
    distinct_merchants_1h: int
    distinct_countries_24h: int
    seconds_since_last_tx: float
    is_new_device: int
    is_cross_border: int
    velocity_ratio_1m_1h: float

    @classmethod
    def feature_names(cls) -> List[str]:
        return [
            "amount",
            "tx_count_1m",
            "tx_count_15m",
            "tx_count_1h",
            "tx_count_24h",
            "amount_sum_1h",
            "amount_mean_24h",
            "amount_std_24h",
            "amount_zscore",
            "distinct_merchants_1h",
            "distinct_countries_24h",
            "seconds_since_last_tx",
            "is_new_device",
            "is_cross_border",
            "velocity_ratio_1m_1h",
        ]

    def to_model_array(self) -> List[float]:
        return [float(getattr(self, name)) for name in self.feature_names()]


class PredictionResponse(BaseModel):
    """Real-time fraud scoring API response."""

    transaction_id: str
    user_id: str
    fraud_probability: float
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    model_version: str
    shadow_probability: Optional[float] = None
    latency_ms: float
    features: FeatureVector


class FeatureDriftMetric(BaseModel):
    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    status: Literal["OK", "WARNING", "CRITICAL"]


class DriftReport(BaseModel):
    sample_size: int
    overall_status: Literal["OK", "WARNING", "CRITICAL"]
    drifted_features: List[str]
    metrics: Dict[str, FeatureDriftMetric]
