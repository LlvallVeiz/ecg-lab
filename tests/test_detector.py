import unittest

import numpy as np

from ecg_lab.detector import detect_qrs, pan_tompkins_stages
from ecg_lab.generator import generate_ecg


def assert_peaks_match(case, planted, detected, fs_hz, tolerance_s=0.1):
    """Every planted beat has a detected beat within ``tolerance_s``."""
    case.assertLessEqual(abs(len(planted) - len(detected)), 1)
    for truth in planted:
        if len(detected) == 0:
            case.fail("no beats detected")
        nearest = np.min(np.abs(detected - truth)) / fs_hz
        case.assertLessEqual(
            nearest, tolerance_s,
            f"planted peak at {truth / fs_hz:.3f}s has no detection "
            f"within {tolerance_s}s (nearest {nearest:.3f}s away)",
        )


class TestDetector(unittest.TestCase):
    def test_clean_signal_exact_count_and_timing(self):
        ecg = generate_ecg(
            duration_s=10, heart_rate_bpm=60, hrv_sd_s=0.0,
            baseline_wander_amplitude_mv=0.0, noise_std_mv=0.0, seed=0,
        )
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        self.assertEqual(len(result.r_peak_indices), len(ecg.r_peak_indices))
        assert_peaks_match(self, ecg.r_peak_indices, result.r_peak_indices,
                           ecg.fs_hz)

    def test_default_noisy_signal(self):
        # Default wander (0.15 mV) + noise (0.02 mV) + HRV.
        ecg = generate_ecg(duration_s=20, heart_rate_bpm=72, seed=42)
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        assert_peaks_match(self, ecg.r_peak_indices, result.r_peak_indices,
                           ecg.fs_hz)

    def test_various_heart_rates(self):
        for hr, seed in [(50, 3), (72, 42), (100, 7), (150, 5)]:
            with self.subTest(hr=hr):
                ecg = generate_ecg(duration_s=20, heart_rate_bpm=hr, seed=seed)
                result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
                assert_peaks_match(
                    self, ecg.r_peak_indices, result.r_peak_indices, ecg.fs_hz
                )

    def test_stronger_wander_and_noise(self):
        ecg = generate_ecg(
            duration_s=20, heart_rate_bpm=65, seed=9,
            baseline_wander_amplitude_mv=0.30, noise_std_mv=0.05,
        )
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        assert_peaks_match(self, ecg.r_peak_indices, result.r_peak_indices,
                           ecg.fs_hz)

    def test_detected_hr_recovers_planted_bpm(self):
        ecg = generate_ecg(duration_s=30, heart_rate_bpm=80, seed=21)
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        detected_hr = 60.0 / np.mean(result.rr_intervals_s)
        self.assertAlmostEqual(detected_hr, 80.0, delta=3.0)
        self.assertAlmostEqual(
            detected_hr, ecg.mean_heart_rate_bpm, delta=1.0
        )

    def test_refractory_period_no_double_detections(self):
        ecg = generate_ecg(duration_s=20, seed=42)
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        spacings = np.diff(result.r_peak_indices) / ecg.fs_hz
        self.assertTrue(np.all(spacings > 0.200))

    def test_flat_signal_no_peaks(self):
        result = detect_qrs(np.zeros(2500), 250.0)
        self.assertEqual(len(result.r_peak_indices), 0)

    def test_stages_shapes(self):
        ecg = generate_ecg(duration_s=5, seed=42)
        stages = pan_tompkins_stages(ecg.signal_mv, ecg.fs_hz)
        for stage in (stages.bandpassed, stages.derivative,
                      stages.squared, stages.integrated):
            self.assertEqual(stage.shape, ecg.signal_mv.shape)
        self.assertTrue(np.all(stages.squared >= 0))
        self.assertTrue(np.all(stages.integrated >= 0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            detect_qrs(np.zeros((10, 2)), 250.0)
        with self.assertRaises(ValueError):
            detect_qrs(np.zeros(100), 0.0)


if __name__ == "__main__":
    unittest.main()
