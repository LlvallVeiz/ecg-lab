import unittest

import numpy as np

from ecg_lab.metrics import (
    ectopic_interval_indices,
    flag_ectopic_intervals,
    hrv_metrics,
    rr_intervals_s,
)


class TestMetrics(unittest.TestCase):
    def test_hrv_hand_computed(self):
        # RR = [0.80, 0.82, 0.78, 0.81] s, worked out by hand:
        #   mean RR = 3.21 / 4 = 0.8025 s  ->  HR = 60/0.8025 = 74.766 bpm
        #   deviations: -0.0025, +0.0175, -0.0225, +0.0075
        #   squared sum = 875e-6; sample var = 875e-6/3 -> SDNN = 0.017078 s
        #   successive diffs: +0.02, -0.04, +0.03
        #   squared mean = 0.0029/3 -> RMSSD = 0.031091 s
        #   no |diff| > 0.050 s -> pNN50 = 0%
        m = hrv_metrics(np.array([0.80, 0.82, 0.78, 0.81]))
        self.assertEqual(m.n_intervals, 4)
        self.assertAlmostEqual(m.mean_rr_s, 0.8025, places=9)
        self.assertAlmostEqual(m.mean_hr_bpm, 74.766355, places=5)
        self.assertAlmostEqual(m.sdnn_s, 0.01707825, places=7)
        self.assertAlmostEqual(m.rmssd_s, 0.03109126, places=7)
        self.assertAlmostEqual(m.pnn50_percent, 0.0, places=9)
        self.assertAlmostEqual(m.min_rr_s, 0.78, places=9)
        self.assertAlmostEqual(m.max_rr_s, 0.82, places=9)

    def test_hrv_pnn50_and_rmssd(self):
        # RR = [0.8, 0.9, 0.8]: diffs +0.1, -0.1 (both > 50 ms).
        # RMSSD = sqrt((0.01 + 0.01)/2) = 0.1 s; pNN50 = 100%.
        # mean = 0.8333 s; sample SDNN = sqrt(0.006667/2) = 0.057735 s.
        m = hrv_metrics(np.array([0.8, 0.9, 0.8]))
        self.assertAlmostEqual(m.rmssd_s, 0.1, places=9)
        self.assertAlmostEqual(m.pnn50_percent, 100.0, places=9)
        self.assertAlmostEqual(m.sdnn_s, 0.05773503, places=7)
        self.assertAlmostEqual(m.mean_hr_bpm, 72.0, places=9)

    def test_hrv_single_interval(self):
        m = hrv_metrics(np.array([0.75]))
        self.assertAlmostEqual(m.mean_hr_bpm, 80.0, places=9)
        self.assertEqual(m.sdnn_s, 0.0)
        self.assertEqual(m.rmssd_s, 0.0)
        self.assertEqual(m.pnn50_percent, 0.0)

    def test_hrv_validation(self):
        with self.assertRaises(ValueError):
            hrv_metrics(np.array([]))
        with self.assertRaises(ValueError):
            hrv_metrics(np.array([0.8, -0.1]))

    def test_rr_intervals_from_indices(self):
        rr = rr_intervals_s(np.array([0, 250, 475]), 250.0)
        np.testing.assert_allclose(rr, [1.0, 0.9])
        self.assertEqual(rr_intervals_s(np.array([100]), 250.0).size, 0)

    def test_ectopic_flagging(self):
        # Median is 0.80 s. 0.48 is 40% short, 1.12 is 40% long,
        # 0.96 is exactly +20% (not flagged: rule is strictly > 20%),
        # 0.97 is +21.25% (flagged).
        rr = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.48, 1.12, 0.96, 0.97])
        mask = flag_ectopic_intervals(rr)
        np.testing.assert_array_equal(
            mask,
            [False, False, False, False, False, True, True, False, True],
        )
        self.assertEqual(ectopic_interval_indices(rr), [5, 6, 8])

    def test_ectopic_none_in_regular_rhythm(self):
        rr = np.array([0.80, 0.81, 0.79, 0.80, 0.82])
        self.assertEqual(ectopic_interval_indices(rr), [])

    def test_ectopic_custom_threshold(self):
        rr = np.array([0.8, 0.8, 0.8, 0.88])  # +10% over the 0.8 median
        self.assertEqual(ectopic_interval_indices(rr), [])
        self.assertEqual(
            ectopic_interval_indices(rr, threshold_fraction=0.05), [3]
        )


if __name__ == "__main__":
    unittest.main()
