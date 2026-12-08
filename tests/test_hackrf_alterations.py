"""Verify known signal changes, original preservation, labels, and serialization."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alter_hackrf import alter, build, sha256, window_labels
from analyze_iq import IQ_DTYPE, load_capture


class HackRFAlterationChecks(unittest.TestCase):
    def test_tone_residual_has_requested_frequency_and_amplitude(self):
        rate = 1000
        original = np.ones(3000, dtype=IQ_DTYPE)
        changed = alter(original, rate, "tone_interference", 1000, 2000, 200, 100, 0.5, 0.2)
        residual = changed[1000:2000] - original[1000:2000]
        frequency = np.fft.fftfreq(1000, 1 / rate)[np.abs(np.fft.fft(residual)).argmax()]
        self.assertEqual(frequency, 200)
        np.testing.assert_allclose(np.abs(residual), 0.5, atol=2e-7)
        np.testing.assert_array_equal(changed[:1000], original[:1000])
        np.testing.assert_array_equal(changed[2000:], original[2000:])
        np.testing.assert_array_equal(original, np.ones(3000))

    def test_frequency_translation_and_dropout(self):
        rate = 1000
        original = np.exp(2j * np.pi * 50 * np.arange(3000) / rate).astype(IQ_DTYPE)
        shifted = alter(original, rate, "frequency_shift", 1000, 2000, 200, 100, 0.5, 0)
        peak = np.fft.fftfreq(1000, 1 / rate)[np.abs(np.fft.fft(shifted[1000:2000])).argmax()]
        self.assertEqual(peak, 150)
        np.testing.assert_allclose(np.abs(shifted), np.abs(original), atol=2e-7)
        dropped = alter(original, rate, "dropout", 1000, 2000, 200, 100, 0.5, 0)
        self.assertTrue(np.all(dropped[1000:2000] == 0))
        np.testing.assert_array_equal(dropped[:1000], original[:1000])
        np.testing.assert_array_equal(dropped[2000:], original[2000:])

    def test_partial_window_labels(self):
        rows = list(window_labels(250, 1000, 75, 225))
        self.assertEqual([r["altered_fraction"] for r in rows], [0.25, 1, 0.5])
        self.assertEqual(rows[-1]["stop_sample_exclusive"], 250)

    def test_build_round_trip_repeatability_and_validation(self):
        with tempfile.TemporaryDirectory(prefix="hackrf-alter-test-") as directory:
            root = Path(directory)
            source = root / "original.iq"
            np.exp(2j * np.pi * 50 * np.arange(3000) / 1000).astype(IQ_DTYPE).tofile(source)
            source.with_suffix(".json").write_text(json.dumps({
                "source": "HackRF One receive-only", "format": "cf32_le",
                "sample_rate_hz": 1000, "sample_count": 3000, "center_frequency_hz": 90700000,
            }), encoding="utf-8")
            before = sha256(source)
            options = dict(tone_hz=200, shift_hz=100)
            a = build(source, root / "first", **options)
            b = build(source, root / "second", **options)
            self.assertEqual(sha256(source), before)
            self.assertEqual(a, b)
            for entry in a["variants"]:
                iq, rate = load_capture(root / "first" / entry["iq_file"])
                self.assertEqual((len(iq), rate), (3000, 1000))
                self.assertEqual(entry["altered_windows"], 10)
                self.assertEqual(entry["total_windows"], 30)
                self.assertTrue(entry["outside_event_identical"])
            for bad in (dict(tone_hz=500), dict(start_seconds=3), dict(ratio=float("nan")), dict(seed=-1)):
                invalid = options | bad
                with self.assertRaises(ValueError):
                    build(source, root / "invalid", **invalid)
                self.assertFalse((root / "invalid").exists())
            with self.assertRaises(ValueError):
                build(source, root / "first", **options)


if __name__ == "__main__":
    unittest.main()
