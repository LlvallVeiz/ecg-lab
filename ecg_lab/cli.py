"""Command-line interface: ``python3 -m ecg_lab <command> [options]``.

Commands
--------
generate  Generate a synthetic ECG (optionally writing it to CSV).
detect    Generate (or load a CSV) and run Pan-Tompkins QRS detection.
hrv       Detect beats and print HR / HRV metrics + ectopic flags.
plot      Generate, detect and save an ECG + RR-tachogram figure (PNG).

All output is descriptive signal processing on synthetic or supplied
data.  Nothing here diagnoses anything.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .detector import detect_qrs
from .generator import SyntheticECG, generate_ecg
from .metrics import ectopic_interval_indices, hrv_metrics
from .plotting import plot_ecg


def _parse_ectopic(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    return tuple(int(part) for part in text.split(",") if part.strip())


def _add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--duration", type=float, default=10.0,
                        help="recording length in seconds (default 10)")
    parser.add_argument("--fs", type=float, default=250.0,
                        help="sampling rate in Hz (default 250)")
    parser.add_argument("--hr", type=float, default=72.0,
                        help="mean heart rate in bpm (default 72)")
    parser.add_argument("--hrv-sd-ms", type=float, default=20.0,
                        help="RR-interval jitter SD in ms (default 20)")
    parser.add_argument("--noise", type=float, default=0.020,
                        help="white-noise SD in mV (default 0.020)")
    parser.add_argument("--baseline", type=float, default=0.15,
                        help="baseline-wander amplitude in mV (default 0.15)")
    parser.add_argument("--ectopic", type=str, default="",
                        help="comma-separated premature-beat indices, e.g. 5,9")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default 42)")


def _generate_from_args(args: argparse.Namespace) -> SyntheticECG:
    return generate_ecg(
        duration_s=args.duration,
        fs_hz=args.fs,
        heart_rate_bpm=args.hr,
        hrv_sd_s=args.hrv_sd_ms / 1000.0,
        baseline_wander_amplitude_mv=args.baseline,
        noise_std_mv=args.noise,
        ectopic_beat_indices=_parse_ectopic(args.ectopic),
        seed=args.seed,
    )


def _load_csv(path: str, fs_fallback: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Load a ``time_s,signal_mv`` CSV (header optional).

    Returns ``(time_s, signal_mv, fs_hz)``.  If the file has a single
    column it is treated as the signal and ``fs_fallback`` is used.
    """
    rows: list[list[float]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            try:
                rows.append([float(cell) for cell in row])
            except ValueError:
                continue  # header row
    if len(rows) < 2:
        raise ValueError(f"{path}: need at least two numeric rows")
    data = np.asarray(rows, dtype=float)
    if data.shape[1] >= 2:
        time_s, signal = data[:, 0], data[:, 1]
        steps = np.diff(time_s)
        steps = steps[steps > 0]
        fs_hz = float(1.0 / np.median(steps)) if steps.size else fs_fallback
    else:
        signal = data[:, 0]
        fs_hz = fs_fallback
        time_s = np.arange(signal.size, dtype=float) / fs_hz
    return time_s, signal, fs_hz


def _signal_from_args(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float, SyntheticECG | None]:
    """Either load ``--input`` CSV or generate a synthetic recording."""
    if getattr(args, "input", None):
        time_s, signal, fs_hz = _load_csv(args.input, args.fs)
        return time_s, signal, fs_hz, None
    ecg = _generate_from_args(args)
    return ecg.time_s, ecg.signal_mv, ecg.fs_hz, ecg


def _cmd_generate(args: argparse.Namespace) -> int:
    ecg = _generate_from_args(args)
    print(f"generated {ecg.time_s.size} samples "
          f"({args.duration:.1f} s at {ecg.fs_hz:.0f} Hz, seed {args.seed})")
    print(f"planted beats: {ecg.r_peak_indices.size} "
          f"(mean HR {ecg.mean_heart_rate_bpm:.1f} bpm)")
    print("planted R-peak times (s): "
          + ", ".join(f"{t:.3f}" for t in ecg.r_peak_times_s))
    if args.output:
        output = Path(args.output)
        if output.parent != Path(""):
            output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            output,
            np.column_stack([ecg.time_s, ecg.signal_mv]),
            delimiter=",",
            header="time_s,signal_mv",
            comments="",
            fmt="%.6f",
        )
        print(f"wrote {output}")
    return 0


def _print_detection(ecg: SyntheticECG | None, detected: np.ndarray,
                     fs_hz: float) -> None:
    if ecg is not None:
        print(f"planted beats:  {ecg.r_peak_indices.size} "
              f"(mean HR {ecg.mean_heart_rate_bpm:.1f} bpm)")
    print(f"detected beats: {detected.size}")
    print("detected R-peak times (s): "
          + ", ".join(f"{t:.3f}" for t in detected / fs_hz))
    if detected.size >= 2:
        metrics = hrv_metrics(np.diff(detected) / fs_hz)
        print(f"detected mean HR: {metrics.mean_hr_bpm:.1f} bpm")


def _cmd_detect(args: argparse.Namespace) -> int:
    _, signal, fs_hz, ecg = _signal_from_args(args)
    result = detect_qrs(signal, fs_hz)
    _print_detection(ecg, result.r_peak_indices, fs_hz)
    return 0


def _cmd_hrv(args: argparse.Namespace) -> int:
    _, signal, fs_hz, ecg = _signal_from_args(args)
    result = detect_qrs(signal, fs_hz)
    _print_detection(ecg, result.r_peak_indices, fs_hz)
    rr = result.rr_intervals_s
    if rr.size == 0:
        print("not enough detected beats for HRV metrics")
        return 0
    metrics = hrv_metrics(rr)
    print(f"RR intervals: {metrics.n_intervals} "
          f"(mean {metrics.mean_rr_ms:.1f} ms, "
          f"min {metrics.min_rr_s * 1000:.1f} ms, "
          f"max {metrics.max_rr_s * 1000:.1f} ms)")
    print(f"mean HR:  {metrics.mean_hr_bpm:.1f} bpm")
    print(f"SDNN:     {metrics.sdnn_ms:.1f} ms")
    print(f"RMSSD:    {metrics.rmssd_ms:.1f} ms")
    print(f"pNN50:    {metrics.pnn50_percent:.1f} %")
    flagged = ectopic_interval_indices(rr)
    if flagged:
        print("ectopic-flagged RR intervals (>20% from median): "
              + ", ".join(
                  f"#{i} ({rr[i] * 1000:.0f} ms, ends at beat {i + 1})"
                  for i in flagged
              ))
    else:
        print("ectopic-flagged RR intervals: none")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    time_s, signal, fs_hz, ecg = _signal_from_args(args)
    result = detect_qrs(signal, fs_hz)
    _print_detection(ecg, result.r_peak_indices, fs_hz)
    output = plot_ecg(
        time_s,
        signal,
        args.output,
        detected_r_peaks=result.r_peak_indices,
        ground_truth_r_peaks=ecg.r_peak_indices if ecg is not None else None,
        integrated=result.integrated,
    )
    print(f"wrote {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ecg_lab",
        description=(
            "Synthetic ECG generation, Pan-Tompkins QRS detection and "
            "HRV metrics. Descriptive signal processing only - not a "
            "medical or diagnostic tool."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="generate a synthetic ECG")
    _add_generation_args(gen)
    gen.add_argument("--output", type=str, default="",
                     help="optional CSV path (time_s,signal_mv)")
    gen.set_defaults(func=_cmd_generate)

    for name, func, help_text in (
        ("detect", _cmd_detect, "detect R peaks (Pan-Tompkins)"),
        ("hrv", _cmd_hrv, "detect beats and print HR/HRV metrics"),
        ("plot", _cmd_plot, "save an ECG + detection plot as PNG"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        _add_generation_args(sub)
        sub.add_argument("--input", type=str, default="",
                         help="CSV file (time_s,signal_mv) instead of "
                              "generating a synthetic ECG")
        if name == "plot":
            sub.add_argument("--output", type=str, default="ecg.png",
                             help="PNG output path (default ecg.png)")
        sub.set_defaults(func=func)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
