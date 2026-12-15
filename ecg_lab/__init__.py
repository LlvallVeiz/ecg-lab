"""ecg-lab: synthetic ECG generation, Pan-Tompkins QRS detection, HRV.

Descriptive signal processing for learning and experimentation only.
This package does not diagnose, classify disease, or replace any
medical device or professional judgement.
"""

from .detector import DetectionResult, detect_qrs, pan_tompkins_stages
from .filters import bandpass_filter, moving_average
from .generator import BASE_WAVES, SyntheticECG, WaveComponent, generate_ecg
from .metrics import (
    HRVMetrics,
    ectopic_interval_indices,
    flag_ectopic_intervals,
    hrv_metrics,
    rr_intervals_s,
)

__version__ = "0.1.0"

__all__ = [
    "BASE_WAVES",
    "DetectionResult",
    "HRVMetrics",
    "SyntheticECG",
    "WaveComponent",
    "__version__",
    "bandpass_filter",
    "detect_qrs",
    "ectopic_interval_indices",
    "flag_ectopic_intervals",
    "generate_ecg",
    "hrv_metrics",
    "moving_average",
    "pan_tompkins_stages",
    "rr_intervals_s",
]
