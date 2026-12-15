"""Synthetic ECG generation with a documented Gaussian P-QRS-T model.

The model is deliberately transparent rather than clinically realistic.
Every heartbeat is the sum of five Gaussian waves (P, Q, R, S and T)::

    wave(t) = A * exp(-(t - t_R - offset)^2 / (2 * sigma^2))

where ``t_R`` is the planted R-peak time, ``A`` is the wave amplitude in
millivolts, ``offset`` is the wave centre relative to the R peak and
``sigma`` is the Gaussian width in seconds.  Beat times come from RR
intervals drawn around ``60 / heart_rate_bpm`` with Gaussian heart-rate
variability (HRV).  Optional baseline wander (a low-frequency sinusoid,
as produced by respiration / electrode motion), white muscle noise and
50/60 Hz power-line interference are added on top.

This is a signal-processing teaching model.  It is descriptive only and
must not be used for diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WaveComponent:
    """One Gaussian wave of the P-QRS-T complex."""

    name: str
    amplitude_mv: float
    offset_s: float
    sigma_s: float


# Typical surface-ECG proportions (lead-II-like), in millivolts / seconds.
# P: ~0.15 mV, PR segment places its centre ~160 ms before R.
# Q: small negative deflection just before R.
# R: dominant ~1 mV spike, narrow (sigma 8 ms -> QRS width ~80 ms).
# S: negative deflection just after R.
# T: ~0.3 mV repolarisation wave; its offset is rescaled per recording
#    (see ``_t_wave_offset_s``) because the QT interval shortens as the
#    heart rate rises.
BASE_WAVES: tuple[WaveComponent, ...] = (
    WaveComponent("P", amplitude_mv=0.15, offset_s=-0.160, sigma_s=0.020),
    WaveComponent("Q", amplitude_mv=-0.10, offset_s=-0.020, sigma_s=0.006),
    WaveComponent("R", amplitude_mv=1.00, offset_s=0.000, sigma_s=0.008),
    WaveComponent("S", amplitude_mv=-0.25, offset_s=0.020, sigma_s=0.007),
    WaveComponent("T", amplitude_mv=0.30, offset_s=0.300, sigma_s=0.035),
)

# Physiological guard rails for the *mean* rate and for single RR intervals.
MIN_HEART_RATE_BPM = 30.0
MAX_HEART_RATE_BPM = 200.0
MIN_RR_S = 0.30  # 200 bpm instantaneous
MAX_RR_S = 2.00  # 30 bpm instantaneous


@dataclass(frozen=True)
class SyntheticECG:
    """A generated recording plus its ground truth."""

    time_s: np.ndarray
    signal_mv: np.ndarray
    fs_hz: float
    r_peak_indices: np.ndarray  # sample indices of the planted R peaks
    parameters: dict = field(default_factory=dict)

    @property
    def r_peak_times_s(self) -> np.ndarray:
        """Planted R-peak times in seconds."""
        return self.r_peak_indices / self.fs_hz

    @property
    def rr_intervals_s(self) -> np.ndarray:
        """Planted RR intervals in seconds (empty if fewer than 2 beats)."""
        if self.r_peak_indices.size < 2:
            return np.empty(0, dtype=float)
        return np.diff(self.r_peak_indices) / self.fs_hz

    @property
    def mean_heart_rate_bpm(self) -> float:
        """Mean heart rate implied by the planted RR intervals."""
        rr = self.rr_intervals_s
        if rr.size == 0:
            return float("nan")
        return float(60.0 / np.mean(rr))


def _t_wave_offset_s(mean_rr_s: float) -> float:
    """T-wave centre offset, shortened at higher heart rates.

    Uses the same square-root RR dependence as Bazett's QT correction
    (QTc = QT / sqrt(RR)): keeping QTc constant gives QT proportional to
    sqrt(RR).  The constant 0.32 s puts the T centre at ~0.29 s for a
    resting RR of 0.833 s (72 bpm).
    """
    return 0.32 * float(np.sqrt(mean_rr_s))


def _beat_times_s(
    duration_s: float,
    mean_rr_s: float,
    hrv_sd_s: float,
    rng: np.random.Generator,
    ectopic_beat_indices: tuple[int, ...],
    ectopic_coupling_factor: float,
) -> np.ndarray:
    """Plant R-peak times: first beat at 0.6 s, then RR by RR."""
    # Keep 0.5 s of tail so the last T wave fits inside the recording.
    last_allowed = duration_s - 0.5
    times = [0.6]
    while True:
        rr = float(rng.normal(loc=mean_rr_s, scale=hrv_sd_s)) if hrv_sd_s > 0 else mean_rr_s
        rr = float(np.clip(rr, MIN_RR_S, MAX_RR_S))
        nxt = times[-1] + rr
        if nxt > last_allowed:
            break
        times.append(nxt)

    beat_times = np.asarray(times, dtype=float)

    # A premature (ectopic) beat fires early: the RR interval ending at
    # that beat shrinks by the coupling factor and the following interval
    # stretches by the same absolute amount (compensatory pause), because
    # the subsequent beat times are left unchanged.
    for idx in ectopic_beat_indices:
        if not 1 <= idx < beat_times.size - 1:
            raise ValueError(
                f"ectopic beat index {idx} out of range; need "
                f"1 <= index < {beat_times.size - 1} for this recording"
            )
        preceding_rr = beat_times[idx] - beat_times[idx - 1]
        shift = (1.0 - ectopic_coupling_factor) * preceding_rr
        if preceding_rr - shift < MIN_RR_S:
            raise ValueError("ectopic coupling would make an RR interval too short")
        beat_times[idx] -= shift

    return beat_times


def generate_ecg(
    duration_s: float = 10.0,
    fs_hz: float = 250.0,
    heart_rate_bpm: float = 72.0,
    hrv_sd_s: float = 0.020,
    baseline_wander_amplitude_mv: float = 0.15,
    baseline_wander_freq_hz: float = 0.30,
    noise_std_mv: float = 0.020,
    powerline_amplitude_mv: float = 0.0,
    powerline_freq_hz: float = 50.0,
    ectopic_beat_indices: tuple[int, ...] = (),
    ectopic_coupling_factor: float = 0.6,
    seed: int | None = 42,
) -> SyntheticECG:
    """Generate a synthetic ECG recording with known R-peak locations.

    Parameters
    ----------
    duration_s:
        Recording length in seconds (must be >= 2 s so at least one full
        beat plus its T wave fits).
    fs_hz:
        Sampling rate in Hz (typical ECG: 250-1000 Hz).
    heart_rate_bpm:
        Mean heart rate; the mean RR interval is ``60 / heart_rate_bpm``.
    hrv_sd_s:
        Standard deviation of the Gaussian RR-interval jitter, in
        seconds.  ``0`` gives a perfectly regular rhythm.
    baseline_wander_amplitude_mv / baseline_wander_freq_hz:
        Amplitude (mV) and frequency (Hz) of the sinusoidal baseline
        wander.  Respiration-related wander sits around 0.15-0.35 Hz.
    noise_std_mv:
        Standard deviation of additive white (muscle) noise, in mV.
    powerline_amplitude_mv / powerline_freq_hz:
        Optional mains interference (50 Hz in most of the world, 60 Hz
        in the Americas).
    ectopic_beat_indices:
        Beat indices (1-based in effect: index 0 is the first beat and
        cannot be premature) to shift earlier as premature beats.
    ectopic_coupling_factor:
        Fraction of the preceding RR interval at which a premature beat
        fires; 0.6 means it arrives after only 60% of the normal RR.
    seed:
        Seed for ``numpy.random.default_rng``; identical seeds reproduce
        the identical recording bit for bit.  ``None`` is non-deterministic.

    Returns
    -------
    SyntheticECG with ``time_s``, ``signal_mv``, ``fs_hz``,
    ``r_peak_indices`` (ground truth) and the parameter echo.
    """
    if duration_s < 2.0:
        raise ValueError("duration_s must be at least 2.0 s")
    if fs_hz < 50.0:
        raise ValueError("fs_hz must be at least 50 Hz to resolve the QRS complex")
    if not MIN_HEART_RATE_BPM <= heart_rate_bpm <= MAX_HEART_RATE_BPM:
        raise ValueError(
            f"heart_rate_bpm must be between {MIN_HEART_RATE_BPM} and "
            f"{MAX_HEART_RATE_BPM}"
        )
    if hrv_sd_s < 0 or noise_std_mv < 0 or baseline_wander_amplitude_mv < 0:
        raise ValueError("hrv_sd_s, noise_std_mv and wander amplitude must be >= 0")
    if not 0.3 <= ectopic_coupling_factor < 1.0:
        raise ValueError("ectopic_coupling_factor must be in [0.3, 1.0)")

    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs_hz))
    time_s = np.arange(n_samples, dtype=float) / fs_hz
    mean_rr_s = 60.0 / heart_rate_bpm

    beat_times = _beat_times_s(
        duration_s, mean_rr_s, hrv_sd_s, rng,
        tuple(ectopic_beat_indices), ectopic_coupling_factor,
    )

    # Rescale the T-wave offset for this heart rate; other waves are fixed.
    t_offset = _t_wave_offset_s(mean_rr_s)
    waves = tuple(
        WaveComponent(w.name, w.amplitude_mv,
                       t_offset if w.name == "T" else w.offset_s, w.sigma_s)
        for w in BASE_WAVES
    )

    signal = np.zeros(n_samples, dtype=float)
    # Each beat only influences +-0.7 s around its R peak (the widest wave,
    # T with sigma 35 ms, is negligible beyond ~5 sigma = 175 ms; 0.7 s is
    # generous), so evaluate Gaussians on that window only.
    half_window = int(round(0.7 * fs_hz))
    for t_r in beat_times:
        centre = int(round(t_r * fs_hz))
        lo = max(0, centre - half_window)
        hi = min(n_samples, centre + half_window + 1)
        t_window = time_s[lo:hi]
        for wave in waves:
            signal[lo:hi] += wave.amplitude_mv * np.exp(
                -((t_window - t_r - wave.offset_s) ** 2) / (2.0 * wave.sigma_s**2)
            )

    if baseline_wander_amplitude_mv > 0:
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        signal += baseline_wander_amplitude_mv * np.sin(
            2.0 * np.pi * baseline_wander_freq_hz * time_s + phase
        )
    if powerline_amplitude_mv > 0:
        signal += powerline_amplitude_mv * np.sin(
            2.0 * np.pi * powerline_freq_hz * time_s
        )
    if noise_std_mv > 0:
        signal += rng.normal(loc=0.0, scale=noise_std_mv, size=n_samples)

    r_peak_indices = np.rint(beat_times * fs_hz).astype(int)

    return SyntheticECG(
        time_s=time_s,
        signal_mv=signal,
        fs_hz=float(fs_hz),
        r_peak_indices=r_peak_indices,
        parameters={
            "duration_s": duration_s,
            "fs_hz": fs_hz,
            "heart_rate_bpm": heart_rate_bpm,
            "hrv_sd_s": hrv_sd_s,
            "baseline_wander_amplitude_mv": baseline_wander_amplitude_mv,
            "baseline_wander_freq_hz": baseline_wander_freq_hz,
            "noise_std_mv": noise_std_mv,
            "powerline_amplitude_mv": powerline_amplitude_mv,
            "powerline_freq_hz": powerline_freq_hz,
            "ectopic_beat_indices": tuple(ectopic_beat_indices),
            "ectopic_coupling_factor": ectopic_coupling_factor,
            "seed": seed,
        },
    )
