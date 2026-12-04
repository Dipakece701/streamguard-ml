from datetime import datetime, timedelta, timezone
import pytest

from streamguard.data.generator import generate_transaction_stream
from streamguard.features.store import InMemoryOnlineStore
from streamguard.features.streaming import StreamingFeatureAggregator
from streamguard.schemas import FeatureVector, TransactionEvent


@pytest.mark.asyncio
async def test_online_offline_feature_parity():
    """Verify zero training-serving skew: online streaming features match offline point-in-time features."""
    events = generate_transaction_stream(num_events=120, fraud_rate=0.05, seed=7)
    offline_df = StreamingFeatureAggregator.compute_offline_features(events)

    online_store = InMemoryOnlineStore()
    aggregator = StreamingFeatureAggregator(online_store)

    sorted_events = sorted(events, key=lambda e: e.timestamp)
    for idx, ev in enumerate(sorted_events):
        online_fv = await aggregator.process_event(ev)
        offline_row = offline_df.iloc[idx]
        for fname in FeatureVector.feature_names():
            assert getattr(online_fv, fname) == pytest.approx(float(offline_row[fname]), rel=1e-5, abs=1e-5)


@pytest.mark.asyncio
async def test_sliding_window_velocity_and_device_flags():
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    store = InMemoryOnlineStore()
    agg = StreamingFeatureAggregator(store)

    ev1 = TransactionEvent(
        transaction_id="tx1",
        user_id="u1",
        merchant_id="m1",
        merchant_category="grocery",
        amount=50.0,
        country="US",
        device_id="dev_a",
        timestamp=t0,
    )
    fv1 = await agg.process_event(ev1)
    assert fv1.tx_count_1m == 0
    assert fv1.is_new_device == 0

    ev2 = TransactionEvent(
        transaction_id="tx2",
        user_id="u1",
        merchant_id="m2",
        merchant_category="digital_goods",
        amount=250.0,
        country="GB",
        device_id="dev_b",
        timestamp=t0 + timedelta(seconds=30),
    )
    fv2 = await agg.process_event(ev2)
    assert fv2.tx_count_1m == 1
    assert fv2.tx_count_1h == 1
    assert fv2.distinct_merchants_1h == 1
    assert fv2.is_new_device == 1
    assert fv2.is_cross_border == 1
    assert fv2.seconds_since_last_tx == 30.0
