# ecg-lab

A from-scratch ECG signal-processing lab in Python (NumPy + Matplotlib):
synthetic ECG generation with known ground truth, Pan-Tompkins QRS
detection, RR-interval / heart-rate / HRV metrics, ectopic-interval
flagging, and plots.

> **Descriptive only — no diagnosis.** This project generates synthetic
> signals and computes descriptive statistics on beat series for
> learning and experimentation. It does not diagnose, classify disease,
> or replace any medical device or professional judgement. Do not use
> it on real patient data for clinical decisions.

## What it does

| Piece | Module | Summary |
|---|---|---|
| Synthetic ECG generator | `ecg_lab/generator.py` | P-QRS-T Gaussian-waveform model, HR + HRV, baseline wander, muscle noise, optional power-line interference and premature (ectopic) beats; returns ground-truth R-peak indices |
| Filters | `ecg_lab/filters.py` | Centred moving-average FIR filters; ~5–15 Hz bandpass built from them |
| QRS detector | `ecg_lab/detector.py` | Pan-Tompkins (1985): bandpass → derivative → squaring → 150 ms moving-window integration → adaptive threshold + 200 ms refractory period |
| Metrics | `ecg_lab/metrics.py` | RR intervals, mean HR, SDNN, RMSSD, pNN50, ectopic flagging (>20% from median RR) |
| Plotting | `ecg_lab/plotting.py` | ECG trace with planted vs detected R peaks + RR tachogram (PNG) |
| CLI | `ecg_lab/cli.py` | `generate` / `detect` / `hrv` / `plot` subcommands |

## The synthetic model

Every heartbeat is the sum of five Gaussian waves:

```
wave(t) = A * exp( -(t - t_R - offset)^2 / (2 * sigma^2) )
```

where `t_R` is the planted R-peak time. Default wave parameters
(lead-II-like proportions):

| Wave | Amplitude A (mV) | Offset from R (s) | Sigma (s) |
|------|------------------|-------------------|-----------|
| P | +0.15 | −0.160 | 0.020 |
| Q | −0.10 | −0.020 | 0.006 |
| R | +1.00 | 0.000 | 0.008 |
| S | −0.25 | +0.020 | 0.007 |
| T | +0.30 | +0.32·√(mean RR) ≈ +0.29 at 72 bpm | 0.035 |

The T-wave offset scales with √(RR) — the same square-root dependence
as Bazett's QT correction (QTc = QT/√RR) — because the QT interval
shortens as heart rate rises.

Beat timing:

- Mean RR interval = `60 / heart_rate_bpm` seconds.
- Each RR interval is drawn from `Normal(mean RR, hrv_sd_s)` and
  clipped to [0.30 s, 2.00 s] (200–30 bpm instantaneous).
- A premature (ectopic) beat fires after only
  `ectopic_coupling_factor` (default 0.6) of its preceding RR interval;
  the following interval stretches by the same amount (compensatory
  pause), because later beat times are unchanged.

Artefacts added on top:

- **Baseline wander:** `A_b · sin(2π f_b t + φ)`, default
  A_b = 0.15 mV, f_b = 0.30 Hz (respiration range ≈ 0.15–0.35 Hz),
  random phase φ.
- **Muscle noise:** white Gaussian noise, default SD 0.020 mV.
- **Power-line interference (optional):** sinusoid at 50 Hz (or 60 Hz),
  default amplitude 0.

Generation is seeded (`numpy.random.default_rng(seed)`), so the same
seed reproduces the identical recording bit for bit, and the returned
`r_peak_indices` are the exact ground truth a detector can be scored
against.

## Pan-Tompkins detection

Following Pan & Tompkins (1985), *A Real-Time QRS Detection Algorithm*,
IEEE Trans. Biomed. Eng. 32(3):230–236, adapted to arbitrary sampling
rates with zero-phase (centred) filters so peaks are not shifted:

1. **Bandpass ≈ 5–15 Hz** — subtract a 200 ms moving average
   (high-pass: removes wander and most of the T wave), then smooth with
   a 30 ms moving average (low-pass: attenuates muscle / mains noise).
   QRS energy concentrates in this band.
2. **Derivative** `dy/dt` (central difference) — emphasises the steep
   QRS slopes (~1 mV in ~20 ms) over gentle P/T slopes.
3. **Squaring** — positive-only, non-linearly amplifies large slopes.
4. **Moving-window integration** over 150 ms (about the widest expected
   QRS) — each QRS becomes one smooth hump.
5. **Adaptive threshold** — running signal-peak (SPKI) and noise-peak
   (NPKI) estimates, updated with the original 1/8 learning rate
   (`SPKI ← 0.125·peak + 0.875·SPKI`); a hump is a QRS when it exceeds
   `NPKI + 0.25·(SPKI − NPKI)`. A 200 ms refractory (blanking) period
   after each accepted QRS prevents double-counting one complex.
6. **Refinement** — each accepted hump is refined to the maximum of the
   original signal within ±80 ms; that sample is the reported R peak.

## HR / HRV metrics

Standard time-domain definitions (Task Force of the ESC/NASPE, 1996),
computed from the RR-interval series `RR[0..n−1]` in seconds:

```
mean HR = 60 / mean(RR)                                   [bpm]
SDNN    = sample standard deviation of all RR intervals   [ms]
RMSSD   = sqrt( mean( (RR[i+1] − RR[i])^2 ) )             [ms]
pNN50   = 100 · #{|RR[i+1] − RR[i]| > 50 ms} / (n − 1)    [%]
```

**Ectopic flagging:** an RR interval is flagged when it deviates by
more than 20% from the *median* RR interval
(`|RR − median(RR)| / median(RR) > 0.20`). The median is used so the
abnormal intervals do not drag the reference towards themselves. A
premature beat typically flags two intervals: the short coupling
interval and the long compensatory pause after it.

## Install / run

Requires Python 3.10+, NumPy and Matplotlib:

```bash
pip install -r requirements.txt
```

CLI (`python3 -m ecg_lab <command>`):

```bash
# Generate a synthetic ECG (add --output ecg.csv to save time_s,signal_mv)
python3 -m ecg_lab generate --duration 10 --hr 72 --seed 42

# Detect R peaks and compare against the planted ground truth
python3 -m ecg_lab detect --duration 10 --hr 72 --seed 42

# HR/HRV metrics + ectopic flags, with two planted premature beats
python3 -m ecg_lab hrv --duration 30 --hr 72 --seed 11 --ectopic 10,20

# Save an ECG + detection + RR-tachogram figure
python3 -m ecg_lab plot --duration 10 --seed 42 --output ecg.png

# Or run detection / HRV on your own two-column CSV (time_s,signal_mv)
python3 -m ecg_lab detect --input ecg.csv
python3 -m ecg_lab hrv    --input ecg.csv
```

Common generation options: `--duration` (s), `--fs` (Hz, default 250),
`--hr` (bpm), `--hrv-sd-ms` (RR jitter SD, default 20 ms), `--noise`
(mV), `--baseline` (wander amplitude, mV), `--ectopic` (comma-separated
premature-beat indices), `--seed`.

### Example output (actual run)

```
$ python3 -m ecg_lab detect --duration 10 --hr 72 --seed 42
planted beats:  11 (mean HR 72.6 bpm)
detected beats: 11
detected R-peak times (s): 0.600, 1.440, 2.252, 3.100, 3.952, 4.744, 5.552, 6.392, 7.216, 8.048, 8.864
detected mean HR: 72.6 bpm

$ python3 -m ecg_lab hrv --duration 30 --hr 72 --seed 11 --ectopic 10,20
planted beats:  35 (mean HR 72.2 bpm)
detected beats: 35
detected R-peak times (s): 0.600, 1.432, 2.296, 3.152, 3.976, 4.804, 5.624, 6.472, 7.304, 8.152, 8.628, 9.812, 10.644, 11.492, 12.320, 13.148, 13.988, 14.840, 15.668, 16.500, 17.008, 18.160, 18.964, 19.808, 20.624, 21.420, 22.236, 23.060, 23.872, 24.676, 25.508, 26.360, 27.188, 28.008, 28.848
detected mean HR: 72.2 bpm
RR intervals: 34 (mean 830.8 ms, min 476.0 ms, max 1184.0 ms)
mean HR:  72.2 bpm
SDNN:     118.8 ms
RMSSD:    207.1 ms
pNN50:    18.2 %
ectopic-flagged RR intervals (>20% from median): #9 (476 ms, ends at beat 10), #10 (1184 ms, ends at beat 11), #19 (508 ms, ends at beat 20), #20 (1152 ms, ends at beat 21)
```

All 35 planted beats were detected, and exactly the four intervals
around the two planted premature beats (10 and 20) were flagged.

### Library use

```python
from ecg_lab import generate_ecg, detect_qrs, hrv_metrics, ectopic_interval_indices

ecg = generate_ecg(duration_s=30, heart_rate_bpm=72, seed=42,
                   ectopic_beat_indices=(10, 20))
result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
print(len(ecg.r_peak_indices), "planted vs", len(result.r_peak_indices), "detected")

metrics = hrv_metrics(result.rr_intervals_s)
print(metrics.as_dict())
print("flagged intervals:", ectopic_interval_indices(result.rr_intervals_s))
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

31 tests covering: seeded determinism, ground-truth consistency,
exact detection count/timing on a clean signal, detection within
±0.1 s of every planted beat under wander + noise across 50–150 bpm,
heart-rate recovery, refractory-period spacing, hand-computed
SDNN/RMSSD/pNN50 cases, ectopic flagging (including the exact-20%
boundary), CLI smoke tests for all four subcommands, CSV round-trip,
and PNG plot output.

## Project structure

```
ecg-lab/
├── ecg_lab/
│   ├── __init__.py     # public API re-exports
│   ├── __main__.py     # python3 -m ecg_lab
│   ├── generator.py    # synthetic P-QRS-T ECG + ground truth
│   ├── filters.py      # moving-average / bandpass FIR filters
│   ├── detector.py     # Pan-Tompkins QRS detection
│   ├── metrics.py      # RR, HR, SDNN, RMSSD, pNN50, ectopic flags
│   ├── plotting.py     # ECG + detection + RR tachogram PNG
│   └── cli.py          # generate / detect / hrv / plot
├── tests/
│   ├── test_generator.py
│   ├── test_detector.py
│   ├── test_metrics.py
│   └── test_cli_and_plotting.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Limitations

- The Gaussian P-QRS-T model is a teaching approximation: real ECG
  morphology varies with lead placement, axis, conduction and disease,
  none of which is modelled here. Premature beats keep normal
  morphology; only their timing is abnormal.
- The detector is tuned and tested on this synthetic model (plus
  wander/noise). Real recordings add electrode artefacts, saturation
  and morphology changes that would need proper validation — and a
  validated medical device — before any clinical use.
- HRV numbers from short (10–30 s) synthetic recordings illustrate the
  formulas; standard short-term HRV assessment uses 5-minute
  recordings.

## References

- Pan, J. & Tompkins, W. J. (1985). A Real-Time QRS Detection
  Algorithm. *IEEE Transactions on Biomedical Engineering*, 32(3),
  230–236.
- Task Force of the European Society of Cardiology and the North
  American Society of Pacing and Electrophysiology (1996). Heart Rate
  Variability: Standards of Measurement, Physiological Interpretation
  and Clinical Use. *Circulation*, 93(5), 1043–1065.
- Bazett, H. C. (1920). An Analysis of the Time-Relations of
  Electrocardiograms. *Heart*, 7, 353–370. (QTc = QT/√RR.)
