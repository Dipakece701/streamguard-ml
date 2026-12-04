import json
import math
from typing import Any, Dict, List
import pandas as pd

from streamguard.features.store import OnlineFeatureStore
from streamguard.schemas import FeatureVector, TransactionEvent

WINDOW_1M = 60.0
WINDOW_15M = 900.0
WINDOW_1H = 3600.0
WINDOW_24H = 86400.0


class StreamingFeatureAggregator:
    """
    Stateful sliding-window feature aggregator.

    Uses the exact same deterministic feature logic for both online streaming
    updates and offline point-in-time historical backfills to eliminate
    training-serving skew.
    """

    def __init__(self, online_store: OnlineFeatureStore) -> None:
        self.online_store = online_store

    @staticmethod
    def compute_features(
        event: TransactionEvent,
        prior_events: List[Dict[str, Any]],
    ) -> tuple[FeatureVector, List[Dict[str, Any]]]:
        """Compute point-in-time features for `event` given `prior_events`."""
        now_ts = event.timestamp.timestamp()
        cutoff_24h = now_ts - WINDOW_24H

        # Prune events older than 24h and keep only strictly prior events
        valid_prior = [e for e in prior_events if cutoff_24h <= e["ts"] <= now_ts]

        tx_1m = 0
        tx_15m = 0
        tx_1h = 0
        tx_24h = len(valid_prior)
        amount_sum_1h = 0.0
        amounts_24h: List[float] = []
        merchants_1h = set()
        countries_24h = set()
        known_devices = set()
        last_ts = None

        for prev in valid_prior:
            age = now_ts - prev["ts"]
            amt = float(prev["amount"])
            amounts_24h.append(amt)
            countries_24h.add(prev["country"])
            known_devices.add(prev["device_id"])

            if last_ts is None or prev["ts"] > last_ts:
                last_ts = prev["ts"]

            if age <= WINDOW_1H:
                tx_1h += 1
                amount_sum_1h += amt
                merchants_1h.add(prev["merchant_id"])
            if age <= WINDOW_15M:
                tx_15m += 1
            if age <= WINDOW_1M:
                tx_1m += 1

        if amounts_24h:
            mean_24h = sum(amounts_24h) / len(amounts_24h)
            variance = sum((x - mean_24h) ** 2 for x in amounts_24h) / len(amounts_24h)
            std_24h = math.sqrt(variance)
        else:
            mean_24h = event.amount
            std_24h = 0.0

        zscore = (event.amount - mean_24h) / max(std_24h, 1.0)
        seconds_since_last = (now_ts - last_ts) if last_ts is not None else 86400.0
        is_new_device = 1 if (known_devices and event.device_id not in known_devices) else 0
        is_cross_border = 1 if (countries_24h and event.country not in countries_24h) else 0
        velocity_ratio = (tx_1m + 1) / (tx_1h + 1)

        features = FeatureVector(
            user_id=event.user_id,
            amount=event.amount,
            tx_count_1m=tx_1m,
            tx_count_15m=tx_15m,
            tx_count_1h=tx_1h,
            tx_count_24h=tx_24h,
            amount_sum_1h=round(amount_sum_1h, 4),
            amount_mean_24h=round(mean_24h, 4),
            amount_std_24h=round(std_24h, 4),
            amount_zscore=round(zscore, 4),
            distinct_merchants_1h=len(merchants_1h),
            distinct_countries_24h=len(countries_24h),
            seconds_since_last_tx=round(seconds_since_last, 2),
            is_new_device=is_new_device,
            is_cross_border=is_cross_border,
            velocity_ratio_1m_1h=round(velocity_ratio, 4),
        )

        updated_history = valid_prior + [
            {
                "ts": now_ts,
                "amount": event.amount,
                "merchant_id": event.merchant_id,
                "country": event.country,
                "device_id": event.device_id,
            }
        ]
        return features, updated_history

    async def process_event(self, event: TransactionEvent) -> FeatureVector:
        """Online streaming path: fetch state, compute features, update store."""
        prior = await self.online_store.get_user_history(event.user_id)
        features, updated_history = self.compute_features(event, prior)
        await self.online_store.put_user_history(event.user_id, updated_history)
        await self.online_store.put_latest_features(event.user_id, features)
        return features

    @classmethod
    def compute_offline_features(cls, events: List[TransactionEvent]) -> pd.DataFrame:
        """Offline point-in-time backfill over sorted historical transactions."""
        sorted_events = sorted(events, key=lambda e: e.timestamp)
        user_histories: Dict[str, List[Dict[str, Any]]] = {}
        rows: List[Dict[str, Any]] = []

        for event in sorted_events:
            prior = user_histories.get(event.user_id, [])
            features, updated = cls.compute_features(event, prior)
            user_histories[event.user_id] = updated

            row = features.model_dump()
            row["transaction_id"] = event.transaction_id
            row["timestamp"] = event.timestamp.isoformat()
            row["is_fraud"] = event.is_fraud if event.is_fraud is not None else 0
            rows.append(row)

        return pd.DataFrame(rows)


async def run_kafka_consumer(
    aggregator: StreamingFeatureAggregator,
    bootstrap_servers: str,
    topic: str,
    group_id: str,
) -> None:
    """Distributed mode consumer reading raw transactions from Kafka/Redpanda."""
    from aiokafka import AIOKafkaConsumer

    consumer = AIOKafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="latest",
    )
    await consumer.start()
    try:
        async for msg in consumer:
            event = TransactionEvent.model_validate(msg.value)
            await aggregator.process_event(event)
    finally:
        await consumer.stop()
