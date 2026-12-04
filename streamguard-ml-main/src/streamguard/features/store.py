import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from streamguard.schemas import FeatureVector


class OnlineFeatureStore(ABC):
    """Low-latency online feature store interface for real-time inference & state."""

    @abstractmethod
    async def get_user_history(self, user_id: str) -> List[Dict[str, Any]]:
        """Retrieve recent sliding-window event history for a user."""

    @abstractmethod
    async def put_user_history(self, user_id: str, events: List[Dict[str, Any]]) -> None:
        """Persist updated sliding-window event history for a user."""

    @abstractmethod
    async def get_latest_features(self, user_id: str) -> Optional[FeatureVector]:
        """Retrieve the most recently materialized feature vector for a user."""

    @abstractmethod
    async def put_latest_features(self, user_id: str, features: FeatureVector) -> None:
        """Store the latest materialized feature vector for a user."""


class InMemoryOnlineStore(OnlineFeatureStore):
    """Sub-millisecond in-memory online store for local execution and testing."""

    def __init__(self) -> None:
        self._history: Dict[str, List[Dict[str, Any]]] = {}
        self._features: Dict[str, FeatureVector] = {}

    async def get_user_history(self, user_id: str) -> List[Dict[str, Any]]:
        return self._history.get(user_id, [])

    async def put_user_history(self, user_id: str, events: List[Dict[str, Any]]) -> None:
        self._history[user_id] = events

    async def get_latest_features(self, user_id: str) -> Optional[FeatureVector]:
        return self._features.get(user_id)

    async def put_latest_features(self, user_id: str, features: FeatureVector) -> None:
        self._features[user_id] = features


class RedisOnlineStore(OnlineFeatureStore):
    """Production Redis-backed online feature store with automatic TTL expiration."""

    def __init__(self, redis_url: str, ttl_seconds: int = 86400) -> None:
        import redis.asyncio as aioredis

        self._client = aioredis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl_seconds

    async def get_user_history(self, user_id: str) -> List[Dict[str, Any]]:
        raw = await self._client.get(f"sg:hist:{user_id}")
        return json.loads(raw) if raw else []

    async def put_user_history(self, user_id: str, events: List[Dict[str, Any]]) -> None:
        await self._client.set(f"sg:hist:{user_id}", json.dumps(events), ex=self._ttl)

    async def get_latest_features(self, user_id: str) -> Optional[FeatureVector]:
        raw = await self._client.get(f"sg:feat:{user_id}")
        return FeatureVector.model_validate_json(raw) if raw else None

    async def put_latest_features(self, user_id: str, features: FeatureVector) -> None:
        await self._client.set(f"sg:feat:{user_id}", features.model_dump_json(), ex=self._ttl)


class OfflineFeatureStore:
    """Offline feature store for point-in-time historical training datasets."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def write_features(self, df: pd.DataFrame, dataset_name: str = "training_features.csv") -> Path:
        path = self.base_dir / dataset_name
        df.to_csv(path, index=False)
        return path

    def read_features(self, dataset_name: str = "training_features.csv") -> pd.DataFrame:
        path = self.base_dir / dataset_name
        if not path.exists():
            raise FileNotFoundError(f"Offline feature dataset not found at {path}")
        return pd.read_csv(path)
