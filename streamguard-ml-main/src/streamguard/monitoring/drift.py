import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from scipy.stats import ks_2samp

from streamguard.schemas import DriftReport, FeatureDriftMetric


def _parse_bin_edges(raw_edges: List[Any]) -> np.ndarray:
    parsed = []
    for val in raw_edges:
        if val is None:
            parsed.append(-np.inf)
        elif val == "inf":
            parsed.append(np.inf)
        else:
            parsed.append(float(val))
    return np.array(parsed, dtype=np.float64)


def calculate_psi(expected_proportions: np.ndarray, actual_values: np.ndarray, bin_edges: np.ndarray) -> float:
    """Compute Population Stability Index (PSI) between baseline and live samples."""
    actual_counts, _ = np.histogram(actual_values, bins=bin_edges)
    actual_props = np.clip(actual_counts / max(len(actual_values), 1), 1e-6, None)
    expected_props = np.clip(expected_proportions, 1e-6, None)
    psi = np.sum((actual_props - expected_props) * np.log(actual_props / expected_props))
    return float(max(0.0, psi))


class DriftMonitor:
    """Evaluates live feature distributions against training baseline using PSI and KS tests."""

    def __init__(
        self,
        baseline_stats: Dict[str, Any],
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
        ks_alpha: float = 0.01,
    ) -> None:
        self.baseline_stats = baseline_stats
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.ks_alpha = ks_alpha

    @classmethod
    def from_file(cls, path: Path, **kwargs: Any) -> "DriftMonitor":
        stats = json.loads(path.read_text(encoding="utf-8"))
        return cls(stats, **kwargs)

    def evaluate(self, live_records: List[Dict[str, float]]) -> DriftReport:
        if not live_records:
            return DriftReport(
                sample_size=0,
                overall_status="OK",
                drifted_features=[],
                metrics={},
            )

        metrics: Dict[str, FeatureDriftMetric] = {}
        drifted_features: List[str] = []
        overall_status = "OK"

        for feature, baseline in self.baseline_stats.items():
            live_vals = np.array([float(r[feature]) for r in live_records if feature in r], dtype=np.float64)
            if len(live_vals) == 0:
                continue

            bin_edges = _parse_bin_edges(baseline["bin_edges"])
            expected_props = np.array(baseline["expected_proportions"], dtype=np.float64)
            ref_sample = np.array(baseline["reference_sample"], dtype=np.float64)

            psi = calculate_psi(expected_props, live_vals, bin_edges)
            ks_stat, ks_p = ks_2samp(ref_sample, live_vals)

            if psi >= self.psi_critical or (psi >= self.psi_warning and ks_p < self.ks_alpha):
                status = "CRITICAL"
                drifted_features.append(feature)
                overall_status = "CRITICAL"
            elif psi >= self.psi_warning or ks_p < self.ks_alpha:
                status = "WARNING"
                drifted_features.append(feature)
                if overall_status == "OK":
                    overall_status = "WARNING"
            else:
                status = "OK"

            metrics[feature] = FeatureDriftMetric(
                feature=feature,
                psi=round(psi, 4),
                ks_statistic=round(float(ks_stat), 4),
                ks_p_value=round(float(ks_p), 6),
                status=status,
            )

        return DriftReport(
            sample_size=len(live_records),
            overall_status=overall_status,
            drifted_features=drifted_features,
            metrics=metrics,
        )
