"""RR intervals, heart-rate / HRV metrics and ectopic-beat flagging.

Definitions follow the standard time-domain HRV measures (Task Force of
the European Society of Cardiology / NASPE, 1996):

- mean HR  = 60 / mean(RR)                                   [bpm]
- SDNN     = standard deviation of all RR (NN) intervals     [s or ms]
- RMSSD    = sqrt(mean of squared successive RR differences) [s or ms]
- pNN50    = percentage of successive RR differences > 50 ms [%]

SDNN here uses the sample standard deviation (``ddof=1``); with a single
interval it is reported as 0.  These are descriptive statistics of a
beat series, not a medical assessment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Default relative deviation from the median RR that flags an interval
#: as ectopic / abnormal.  20% is the conventional screening threshold.
ECTOPIC_THRESHOLD_FRACTION = 0.20

#: Successive-difference threshold behind pNN50, in seconds (50 ms).
PNN50_THRESHOLD_S = 0.050


@dataclass(frozen=True)
class HRVMetrics:
    """Time-domain HRV summary of one RR-interval series."""

    n_intervals: int
    mean_rr_s: float
    mean_hr_bpm: float
    sdnn_s: float
    rmssd_s: float
    pnn50_percent: float
    min_rr_s: float
    max_rr_s: float

    @property
    def sdnn_ms(self) -> float:
        return self.sdnn_s * 1000.0

    @property
    def rmssd_ms(self) -> float:
        return self.rmssd_s * 1000.0

    @property
    def mean_rr_ms(self) -> float:
        return self.mean_rr_s * 1000.0

    def as_dict(self) -> dict:
        """Plain-dict view with millisecond units for display / JSON."""
        return {
            "n_intervals": self.n_intervals,
            "mean_rr_ms": round(self.mean_rr_ms, 2),
            "mean_hr_bpm": round(self.mean_hr_bpm, 2),
            "sdnn_ms": round(self.sdnn_ms, 2),
            "rmssd_ms": round(self.rmssd_ms, 2),
            "pnn50_percent": round(self.pnn50_percent, 2),
            "min_rr_ms": round(self.min_rr_s * 1000.0, 2),
            "max_rr_ms": round(self.max_rr_s * 1000.0, 2),
        }


def rr_intervals_s(r_peak_indices: np.ndarray, fs_hz: float) -> np.ndarray:
    """RR intervals in seconds from R-peak sample indices."""
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    peaks = np.asarray(r_peak_indices, dtype=float)
    if peaks.size < 2:
        return np.empty(0, dtype=float)
    return np.diff(peaks) / fs_hz


def hrv_metrics(rr_s: np.ndarray) -> HRVMetrics:
    """Compute mean HR, SDNN, RMSSD and pNN50 for an RR series (seconds)."""
    rr = np.asarray(rr_s, dtype=float)
    if rr.ndim != 1 or rr.size == 0:
        raise ValueError("rr_s must be a non-empty one-dimensional array")
    if np.any(rr <= 0):
        raise ValueError("RR intervals must all be positive")

    mean_rr = float(np.mean(rr))
    sdnn = float(np.std(rr, ddof=1)) if rr.size > 1 else 0.0
    if rr.size > 1:
        successive = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(successive**2)))
        pnn50 = float(
            100.0 * np.count_nonzero(np.abs(successive) > PNN50_THRESHOLD_S)
            / successive.size
        )
    else:
        rmssd = 0.0
        pnn50 = 0.0

    return HRVMetrics(
        n_intervals=int(rr.size),
        mean_rr_s=mean_rr,
        mean_hr_bpm=60.0 / mean_rr,
        sdnn_s=sdnn,
        rmssd_s=rmssd,
        pnn50_percent=pnn50,
        min_rr_s=float(np.min(rr)),
        max_rr_s=float(np.max(rr)),
    )


def flag_ectopic_intervals(
    rr_s: np.ndarray,
    threshold_fraction: float = ECTOPIC_THRESHOLD_FRACTION,
) -> np.ndarray:
    """Boolean mask of RR intervals deviating > ``threshold_fraction``
    (default 20%) from the median RR interval.

    The median (not the mean) is the reference so that the abnormal
    intervals themselves do not drag the reference towards them.  A
    premature beat shows up as a short interval followed by a long
    compensatory interval; both are typically flagged.
    """
    rr = np.asarray(rr_s, dtype=float)
    if rr.ndim != 1:
        raise ValueError("rr_s must be one-dimensional")
    if threshold_fraction < 0:
        raise ValueError("threshold_fraction must be >= 0")
    if rr.size == 0:
        return np.empty(0, dtype=bool)
    median_rr = float(np.median(rr))
    if median_rr <= 0:
        raise ValueError("median RR interval must be positive")
    return np.abs(rr - median_rr) / median_rr > threshold_fraction


def ectopic_interval_indices(
    rr_s: np.ndarray,
    threshold_fraction: float = ECTOPIC_THRESHOLD_FRACTION,
) -> list[int]:
    """Indices of flagged RR intervals (interval i ends at beat i+1)."""
    mask = flag_ectopic_intervals(rr_s, threshold_fraction)
    return [int(i) for i in np.flatnonzero(mask)]
