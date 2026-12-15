import unittest

import numpy as np

from ecg_lab.generator import generate_ecg


class TestGenerator(unittest.TestCase):
    def test_seeded_determinism(self):
        a = generate_ecg(duration_s=10, seed=123)
        b = generate_ecg(duration_s=10, seed=123)
        np.testing.assert_array_equal(a.signal_mv, b.signal_mv)
        np.testing.assert_array_equal(a.r_peak_indices, b.r_peak_indices)

    def test_different_seed_differs(self):
        a = generate_ecg(duration_s=10, seed=1)
        b = generate_ecg(duration_s=10, seed=2)
        self.assertFalse(np.array_equal(a.signal_mv, b.signal_mv))

    def test_shapes_and_ground_truth(self):
        ecg = generate_ecg(duration_s=10, fs_hz=250, seed=42)
        self.assertEqual(ecg.time_s.size, 2500)
        self.assertEqual(ecg.signal_mv.shape, ecg.time_s.shape)
        self.assertGreater(ecg.r_peak_indices.size, 5)
        # Ground-truth indices are inside the recording and increasing.
        self.assertTrue(np.all(np.diff(ecg.r_peak_indices) > 0))
        self.assertGreaterEqual(ecg.r_peak_indices[0], 0)
        self.assertLess(ecg.r_peak_indices[-1], ecg.time_s.size)
        # RR intervals are the diffs of the planted peak times.
        np.testing.assert_allclose(
            ecg.rr_intervals_s, np.diff(ecg.r_peak_times_s)
        )

    def test_clean_signal_r_peak_amplitude(self):
        # No noise / wander / HRV: the signal at a planted R peak is the
        # 1.0 mV R wave plus small Q/S/T tails, so close to 1 mV.
        ecg = generate_ecg(
            duration_s=10, heart_rate_bpm=60, hrv_sd_s=0.0,
            baseline_wander_amplitude_mv=0.0, noise_std_mv=0.0, seed=0,
        )
        peak_values = ecg.signal_mv[ecg.r_peak_indices]
        self.assertTrue(np.all(peak_values > 0.9))
        self.assertTrue(np.all(peak_values < 1.1))
        # Perfectly regular 60 bpm -> every RR is 1.0 s, HR exactly 60.
        np.testing.assert_allclose(ecg.rr_intervals_s, 1.0, atol=1e-9)
        self.assertAlmostEqual(ecg.mean_heart_rate_bpm, 60.0, places=9)

    def test_mean_heart_rate_near_requested(self):
        ecg = generate_ecg(duration_s=60, heart_rate_bpm=72, seed=42)
        self.assertAlmostEqual(ecg.mean_heart_rate_bpm, 72.0, delta=2.0)

    def test_ectopic_beat_shortens_then_lengthens_rr(self):
        ecg = generate_ecg(
            duration_s=30, heart_rate_bpm=60, hrv_sd_s=0.0,
            baseline_wander_amplitude_mv=0.0, noise_std_mv=0.0,
            ectopic_beat_indices=(5,), ectopic_coupling_factor=0.6, seed=0,
        )
        rr = ecg.rr_intervals_s
        # Interval ending at beat 5 is 60% of 1.0 s; the next is 140%.
        self.assertAlmostEqual(rr[4], 0.6, places=6)
        self.assertAlmostEqual(rr[5], 1.4, places=6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            generate_ecg(duration_s=1.0)
        with self.assertRaises(ValueError):
            generate_ecg(heart_rate_bpm=250)
        with self.assertRaises(ValueError):
            generate_ecg(fs_hz=10)
        with self.assertRaises(ValueError):
            generate_ecg(duration_s=10, ectopic_beat_indices=(0,))
        with self.assertRaises(ValueError):
            generate_ecg(noise_std_mv=-0.1)


if __name__ == "__main__":
    unittest.main()
