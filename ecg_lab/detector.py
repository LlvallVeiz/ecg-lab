"""Pan-Tompkins QRS detection.

Implements the classic algorithm of Pan & Tompkins (1985), "A Real-Time
QRS Detection Algorithm", IEEE Transactions on Biomedical Engineering
32(3):230-236, adapted to arbitrary sampling rates:

1. **Bandpass** (~5-15 Hz, see :mod:`ecg_lab.filters`) suppresses
   baseline wander, T waves and muscle noise while keeping QRS energy.
2. **Derivative** emphasises the steep QRS slopes over the gentler
   P/T waves.
3. **Squaring** makes everything positive and amplifies large slopes
   non-linearly.
4. **Moving-window integration** (150 ms window, roughly the widest
   expected QRS duration) turns each QRS into one smooth hump.
5. **Adaptive thresholding**: running estimates of the signal-peak level
   (SPKI) and noise-peak level (NPKI) set the threshold
   ``NPKI + 0.25 * (SPKI - NPKI)``; both estimates are updated with the
   original 1/8 learning rate.  A 200 ms refractory (blanking) period
   after each accepted QRS prevents double-counting one complex.

Finally each accepted integration hump is refined to the maximum of the
original signal within +/-80 ms, which is the reported R peak.  The
filters here are centred (zero-phase), so no group-delay correction is
needed before that refinement step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import bandpass_filter, moving_average

#: Moving-window integration width in seconds (Pan & Tompkins: 150 ms).
INTEGRATION_WINDOW_S = 0.150
#: Blanking period after an accepted QRS, in seconds (Pan & Tompkins: 200 ms).
REFRACTORY_PERIOD_S = 0.200
#: How far around an integration hump to search for the true R maximum.
REFINE_HALF_WINDOW_S = 0.080


@dataclass(frozen=True)
class DetectionResult:
    """Output of :func:`detect_qrs`."""

    r_peak_indices: np.ndarray  # refined R-peak sample indices
    fs_hz: float
    integrated: np.ndarray  # moving-window-integrated signal (for plots)
    bandpassed: np.ndarray  # bandpass-filtered signal (for plots)
    final_threshold: float  # adaptive threshold at the end of the scan

    @property
    def r_peak_times_s(self) -> np.ndarray:
        return self.r_peak_indices / self.fs_hz

    @property
    def rr_intervals_s(self) -> np.ndarray:
        if self.r_peak_indices.size < 2:
            return np.empty(0, dtype=float)
        return np.diff(self.r_peak_indices) / self.fs_hz


@dataclass(frozen=True)
class PanTompkinsStages:
    """Intermediate signals of the detector, exposed for plotting/tests."""

    bandpassed: np.ndarray
    derivative: np.ndarray
    squared: np.ndarray
    integrated: np.ndarray


def pan_tompkins_stages(signal_mv: np.ndarray, fs_hz: float) -> PanTompkinsStages:
    """Run the four signal-conditioning stages of Pan-Tompkins."""
    x = np.asarray(signal_mv, dtype=float)
    if x.ndim != 1:
        raise ValueError("signal_mv must be one-dimensional")
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")

    bandpassed = bandpass_filter(x, fs_hz)
    # Central-difference derivative dy/dt; units mV/s.  The QRS upstroke
    # (~1 mV in ~20 ms) dwarfs P/T slopes (~0.3 mV in ~100 ms).
    derivative = np.gradient(bandpassed, 1.0 / fs_hz)
    squared = derivative**2
    integrated = moving_average(
        squared, int(round(INTEGRATION_WINDOW_S * fs_hz))
    )
    return PanTompkinsStages(
        bandpassed=bandpassed,
        derivative=derivative,
        squared=squared,
        integrated=integrated,
    )


def _local_maxima(x: np.ndarray) -> np.ndarray:
    """Indices i with x[i-1] < x[i] >= x[i+1] (plateau-safe on the right)."""
    if x.size < 3:
        return np.empty(0, dtype=int)
    middle = x[1:-1]
    mask = (middle > x[:-2]) & (middle >= x[2:])
    return np.flatnonzero(mask) + 1


def detect_qrs(signal_mv: np.ndarray, fs_hz: float) -> DetectionResult:
    """Detect R peaks in an ECG signal (mV) sampled at ``fs_hz``.

    Returns a :class:`DetectionResult`.  A flat / empty signal yields no
    peaks rather than an error, so callers can report "no beats found".
    """
    x = np.asarray(signal_mv, dtype=float)
    if x.ndim != 1:
        raise ValueError("signal_mv must be one-dimensional")
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")

    stages = pan_tompkins_stages(x, fs_hz)
    integrated = stages.integrated
    empty = DetectionResult(
        r_peak_indices=np.empty(0, dtype=int),
        fs_hz=float(fs_hz),
        integrated=integrated,
        bandpassed=stages.bandpassed,
        final_threshold=float("nan"),
    )
    if x.size < int(round(0.5 * fs_hz)) or not np.any(integrated > 0):
        return empty

    # --- Adaptive threshold initialisation (first 2 s, Pan & Tompkins) ---
    learning = integrated[: int(round(2.0 * fs_hz))]
    spki = float(np.max(learning))  # signal-peak estimate
    npki = float(np.mean(learning))  # noise-peak estimate
    if spki <= 0:
        return empty

    def threshold() -> float:
        return npki + 0.25 * (spki - npki)

    refractory = int(round(REFRACTORY_PERIOD_S * fs_hz))
    accepted_humps: list[int] = []
    last_accepted = -refractory - 1

    for peak in _local_maxima(integrated):
        peak_value = float(integrated[peak])
        if peak - last_accepted <= refractory:
            # Inside the blanking period: same QRS complex, ignore.  Keep
            # the taller hump if this one is bigger (can happen when the
            # integration window straddles the R peak asymmetrically).
            if accepted_humps and peak_value > integrated[accepted_humps[-1]]:
                accepted_humps[-1] = int(peak)
                last_accepted = int(peak)
            continue
        if peak_value > threshold():
            accepted_humps.append(int(peak))
            last_accepted = int(peak)
            spki = 0.125 * peak_value + 0.875 * spki
        else:
            npki = 0.125 * peak_value + 0.875 * npki

    if not accepted_humps:
        return DetectionResult(
            r_peak_indices=np.empty(0, dtype=int),
            fs_hz=float(fs_hz),
            integrated=integrated,
            bandpassed=stages.bandpassed,
            final_threshold=threshold(),
        )

    # --- Refine each hump to the true R maximum of the original signal ---
    half = int(round(REFINE_HALF_WINDOW_S * fs_hz))
    refined: list[int] = []
    for hump in accepted_humps:
        lo = max(0, hump - half)
        hi = min(x.size, hump + half + 1)
        refined.append(lo + int(np.argmax(x[lo:hi])))

    # Refinement can in principle pull two humps onto the same R peak;
    # enforce the refractory period again, keeping the taller R.
    deduped: list[int] = []
    for idx in refined:
        if deduped and idx - deduped[-1] <= refractory:
            if x[idx] > x[deduped[-1]]:
                deduped[-1] = idx
        else:
            deduped.append(idx)

    return DetectionResult(
        r_peak_indices=np.asarray(deduped, dtype=int),
        fs_hz=float(fs_hz),
        integrated=integrated,
        bandpassed=stages.bandpassed,
        final_threshold=threshold(),
    )
