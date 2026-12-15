"""Matplotlib plots: ECG with detected/planted R peaks, RR tachogram."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: plots are saved to files, never shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_ecg(
    time_s: np.ndarray,
    signal_mv: np.ndarray,
    output_path: str | Path,
    detected_r_peaks: np.ndarray | None = None,
    ground_truth_r_peaks: np.ndarray | None = None,
    integrated: np.ndarray | None = None,
    title: str = "ECG with Pan-Tompkins R-peak detection",
) -> Path:
    """Save a two-panel ECG figure and return its path.

    Top panel: the ECG trace with detected R peaks (red x) and, when
    available, planted ground-truth R peaks (green circles) so missed or
    extra beats are visible at a glance.  Bottom panel: the RR-interval
    tachogram derived from the detected peaks (or, if ``integrated`` is
    given and there are too few peaks, the Pan-Tompkins integration
    signal).
    """
    time_s = np.asarray(time_s, dtype=float)
    signal_mv = np.asarray(signal_mv, dtype=float)
    if time_s.shape != signal_mv.shape or time_s.ndim != 1:
        raise ValueError("time_s and signal_mv must be 1-D arrays of equal length")
    if time_s.size < 2:
        raise ValueError("need at least two samples to plot")

    detected = (
        np.asarray(detected_r_peaks, dtype=int)
        if detected_r_peaks is not None
        else np.empty(0, dtype=int)
    )
    truth = (
        np.asarray(ground_truth_r_peaks, dtype=int)
        if ground_truth_r_peaks is not None
        else np.empty(0, dtype=int)
    )

    fig, (ax_ecg, ax_rr) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=False,
        gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.35},
    )

    ax_ecg.plot(time_s, signal_mv, color="#1f77b4", linewidth=0.9, label="ECG")
    if truth.size:
        ax_ecg.plot(
            time_s[truth], signal_mv[truth], "o", color="#2ca02c",
            markersize=9, markerfacecolor="none", markeredgewidth=1.6,
            label=f"planted R peaks (n={truth.size})",
        )
    if detected.size:
        ax_ecg.plot(
            time_s[detected], signal_mv[detected], "x", color="#d62728",
            markersize=10, markeredgewidth=1.8,
            label=f"detected R peaks (n={detected.size})",
        )
    ax_ecg.set_xlabel("time (s)")
    ax_ecg.set_ylabel("amplitude (mV)")
    ax_ecg.set_title(title)
    ax_ecg.grid(True, alpha=0.3)
    ax_ecg.legend(loc="upper right", fontsize=9)

    if detected.size >= 3:
        rr_ms = np.diff(time_s[detected]) * 1000.0
        ax_rr.plot(
            time_s[detected][1:], rr_ms, "o-", color="#9467bd",
            markersize=4, linewidth=1.0,
        )
        ax_rr.axhline(
            float(np.median(rr_ms)), color="grey", linestyle="--",
            linewidth=1.0, label="median RR",
        )
        # +/-20% band: intervals outside it are flagged as ectopic.
        median_rr = float(np.median(rr_ms))
        ax_rr.axhspan(
            0.8 * median_rr, 1.2 * median_rr, color="grey", alpha=0.12,
            label="+/-20% of median",
        )
        ax_rr.set_ylabel("RR interval (ms)")
        ax_rr.set_title("RR tachogram (detected beats)", fontsize=10)
        ax_rr.legend(loc="best", fontsize=8)
    elif integrated is not None:
        ax_rr.plot(time_s, np.asarray(integrated, dtype=float),
                   color="#ff7f0e", linewidth=0.9)
        ax_rr.set_ylabel("integrated (mV/s)^2")
        ax_rr.set_title("Pan-Tompkins moving-window integration", fontsize=10)
    else:
        ax_rr.text(0.5, 0.5, "too few detected beats for an RR tachogram",
                   ha="center", va="center", transform=ax_rr.transAxes)
        ax_rr.set_ylabel("RR interval (ms)")
    ax_rr.set_xlabel("time (s)")
    ax_rr.grid(True, alpha=0.3)

    output = Path(output_path)
    if output.parent != Path(""):
        output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output
