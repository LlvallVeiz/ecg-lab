"""Small FIR / moving-average filters used by the Pan-Tompkins detector.

Everything here is a centred (zero-phase) moving average, so filtering
does not shift peaks in time.  A moving average of length ``N`` samples
is a low-pass FIR filter whose first spectral null sits at ``fs / N`` Hz;
subtracting a long moving average from the signal is therefore a simple
high-pass filter that removes baseline wander.
"""

from __future__ import annotations

import numpy as np


def _odd_window(window_samples: int) -> int:
    """Round a window length up to the nearest odd number >= 1."""
    window = max(1, int(round(window_samples)))
    return window if window % 2 == 1 else window + 1


def moving_average(signal: np.ndarray, window_samples: int) -> np.ndarray:
    """Centred moving average with reflect padding at the edges.

    Reflect padding (instead of zero padding) avoids dragging the output
    towards zero at the recording boundaries.
    """
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    window = _odd_window(window_samples)
    if window == 1 or x.size == 0:
        return x.copy()
    pad = window // 2
    padded = np.pad(x, pad, mode="reflect")
    kernel = np.full(window, 1.0 / window)
    return np.convolve(padded, kernel, mode="valid")


def bandpass_filter(signal: np.ndarray, fs_hz: float) -> np.ndarray:
    """Approximate the Pan-Tompkins 5-15 Hz bandpass with moving averages.

    Two stages, both zero-phase:

    1. High-pass: subtract a 200 ms moving average.  Baseline wander
       (< 1 Hz) and most of the broad T wave live in that average, so
       subtracting it removes them while the narrow QRS survives.
    2. Low-pass: smooth with a 30 ms moving average, attenuating muscle
       noise and power-line interference above ~30 Hz.

    The QRS complex carries most of its energy between 5 and 15 Hz,
    which is exactly the band this pair of filters emphasises.
    """
    x = np.asarray(signal, dtype=float)
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    baseline = moving_average(x, int(round(0.200 * fs_hz)))
    high_passed = x - baseline
    return moving_average(high_passed, int(round(0.030 * fs_hz)))
