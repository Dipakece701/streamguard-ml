from pathlib import Path
from typing import Optional
import numpy as np
import onnxruntime as ort


class ONNXFraudModel:
    """Low-latency ONNX Runtime wrapper for single-event and batch fraud scoring."""

    def __init__(self, model_path: Path, version: str = "lgbm-onnx-v1.0") -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.version = version

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return probability of fraud (class 1) for shape (N, F) float32 array."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        outputs = self.session.run(None, {self.input_name: arr})
        # With zipmap=False, LightGBM ONNX returns [labels, probabilities(N, 2)]
        probs = outputs[1]
        return np.asarray(probs[:, 1], dtype=np.float64)

    def predict_single(self, feature_row: list[float]) -> float:
        arr = np.array([feature_row], dtype=np.float32)
        return float(self.predict_proba(arr)[0])


class ModelRouter:
    """Manages champion inference and optional non-blocking shadow scoring."""

    def __init__(
        self,
        champion: ONNXFraudModel,
        shadow: Optional[ONNXFraudModel] = None,
    ) -> None:
        self.champion = champion
        self.shadow = shadow

    def score(self, feature_row: list[float]) -> tuple[float, Optional[float]]:
        champ_prob = self.champion.predict_single(feature_row)
        shadow_prob = self.shadow.predict_single(feature_row) if self.shadow else None
        return champ_prob, shadow_prob
