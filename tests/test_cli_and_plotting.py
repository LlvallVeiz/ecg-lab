import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ecg_lab.cli import main
from ecg_lab.detector import detect_qrs
from ecg_lab.generator import generate_ecg
from ecg_lab.plotting import plot_ecg


def run_cli(argv):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = main(argv)
    return code, stdout.getvalue()


class TestCLI(unittest.TestCase):
    def test_generate_smoke(self):
        code, out = run_cli(["generate", "--duration", "10", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertIn("planted beats:", out)

    def test_detect_smoke(self):
        code, out = run_cli(["detect", "--duration", "10", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertIn("planted beats:", out)
        self.assertIn("detected beats:", out)
        self.assertIn("detected mean HR:", out)

    def test_hrv_smoke_with_ectopic(self):
        code, out = run_cli(
            ["hrv", "--duration", "30", "--seed", "11", "--ectopic", "10,20"]
        )
        self.assertEqual(code, 0)
        self.assertIn("SDNN:", out)
        self.assertIn("RMSSD:", out)
        self.assertIn("pNN50:", out)
        self.assertIn("ectopic-flagged RR intervals (>20%", out)

    def test_generate_csv_then_detect_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "ecg.csv")
            code, _ = run_cli(
                ["generate", "--duration", "10", "--seed", "42",
                 "--output", csv_path]
            )
            self.assertEqual(code, 0)
            self.assertTrue(Path(csv_path).exists())

            code, out = run_cli(["detect", "--input", csv_path])
            self.assertEqual(code, 0)
            self.assertIn("detected beats: 11", out)

    def test_plot_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "ecg.png"
            code, out = run_cli(
                ["plot", "--duration", "10", "--seed", "42",
                 "--output", str(png_path)]
            )
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)
            self.assertTrue(png_path.exists())
            self.assertGreater(png_path.stat().st_size, 0)
            # PNG magic bytes.
            self.assertEqual(png_path.read_bytes()[:8],
                             b"\x89PNG\r\n\x1a\n")

    def test_invalid_args_return_error_code(self):
        code, _ = run_cli(["generate", "--hr", "500"])
        self.assertEqual(code, 2)


class TestPlotting(unittest.TestCase):
    def test_plot_ecg_writes_png(self):
        ecg = generate_ecg(duration_s=10, seed=42)
        result = detect_qrs(ecg.signal_mv, ecg.fs_hz)
        with tempfile.TemporaryDirectory() as tmp:
            output = plot_ecg(
                ecg.time_s, ecg.signal_mv, Path(tmp) / "fig.png",
                detected_r_peaks=result.r_peak_indices,
                ground_truth_r_peaks=ecg.r_peak_indices,
                integrated=result.integrated,
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
