"""Regression checks for short-IQ loading, split leakage, and normal-only fitting."""

import io
import pickle
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radioml_data import ArrayUnpickler, load_data, prepare_radioml, save_data
from rfml_features import extract_features
from rfml_model import fit_models, score_iq
from run_rfml import make_test_cases, split_examples


class RFMLChecks(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(__file__).resolve().parents[1]
        (self.workspace / "results").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="rfml-check-", dir=self.workspace / "results")
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to((self.workspace / "results").resolve()))

    def tearDown(self):
        self.temporary.cleanup()

    def examples(self, count=60):
        rng = np.random.default_rng(12)
        return (rng.normal(size=(count, 128)) + 1j * rng.normal(size=(count, 128))).astype(np.complex64)

    def test_legacy_numeric_pickle_and_archive(self):
        iq = self.examples()
        legacy = {("BPSK", np.int64(10)): np.stack([iq.real, iq.imag], axis=1)}
        payload = pickle.dumps(legacy, protocol=2)
        for suffix in (".dat", ".tar.bz2"):
            source = self.root / ("fixture" + suffix)
            if suffix == ".dat":
                source.write_bytes(payload)
            else:
                with tarfile.open(source, "w:bz2") as archive:
                    member = tarfile.TarInfo("nested/format-fixture.dat")
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            output = self.root / (source.name + ".npz")
            prepare_radioml(SimpleNamespace(source=source, out=output,
                                           modulations=["BPSK"], snrs=[10], limit_per_cell=40))
            prepared = load_data(output)
            np.testing.assert_array_equal(prepared["iq"], iq[:40])
            self.assertEqual(prepared["snr_db"].tolist(), [10] * 40)
        self.assertFalse((self.root / "nested").exists())

    def test_pickle_rejects_other_globals(self):
        with self.assertRaises(pickle.UnpicklingError):
            ArrayUnpickler(io.BytesIO(pickle.dumps(eval)), encoding="latin1").load()

    def test_features_and_controlled_changes(self):
        iq = self.examples()
        original = iq.copy()
        features = extract_features(iq)
        self.assertEqual(features.shape, (60, 17))
        self.assertTrue(np.isfinite(features).all())
        silence = extract_features(np.zeros((2, 128), dtype=np.complex64))
        self.assertTrue(np.isfinite(silence).all())
        np.testing.assert_array_equal(silence[:, 3], [1, 1])
        cases, parameters = make_test_cases(iq, 42, 0.75, 0.25)
        np.testing.assert_array_equal(iq, original)
        self.assertEqual(parameters["partial_dropout"]["zeroed_samples"], 32)
        self.assertTrue(np.all(np.sum(cases["partial_dropout"] == 0, axis=1) == 32))
        self.assertTrue(np.all(extract_features(cases["partial_dropout"])[:, 3] >= 0.25))
        with self.assertRaises(ValueError):
            extract_features(np.ones((3, 16), dtype=complex))
        iq[0, 0] = np.nan
        with self.assertRaises(ValueError):
            extract_features(iq)

    def test_duplicate_signals_stay_out_of_other_partitions(self):
        iq = self.examples()
        iq = np.concatenate([iq, iq[:1]])
        data = {"iq": iq, "modulation": np.array(["BPSK"] * len(iq)),
                "snr_db": np.array([10] * len(iq))}
        partitions, removed = split_examples(data, 42)
        self.assertEqual(removed, 1)
        self.assertEqual({name: len(values) for name, values in partitions.items()},
                         {"train": 36, "validation": 12, "test": 12})
        self.assertEqual(len(set(np.concatenate(list(partitions.values())).tolist())), 60)

    def test_threshold_uses_only_normal_validation(self):
        iq = self.examples(100)
        model = fit_models(iq[:60], iq[60:80], 42, 0.05)
        scores, alerts = score_iq(model, iq[60:80])
        for name in scores:
            expected = np.quantile(scores[name], 0.95, method="higher")
            self.assertEqual(model["thresholds"][name], expected)
            self.assertLessEqual(int(alerts[name].sum()), 1)
        with self.assertRaises(ValueError):
            score_iq(model, iq[:, :64])

    def test_saved_model_demo_and_overlap_guard(self):
        iq = self.examples(100)
        model = fit_models(iq[:60], iq[60:80], 42, 0.05)
        model["training_ids"] = ["training-parent"]
        model["validation_ids"] = []
        model["training_validation_hashes"] = []
        path = self.root / "model.joblib"
        joblib.dump(model, path)
        data_path = self.root / "input.npz"
        save_data(data_path, iq[80:83], ["a", "b", "c"], ["BPSK"] * 3, [10] * 3,
                  {"source_kind": "unit-test fixture"}, ["training-parent", "other", "third"])
        result = subprocess.run([
            sys.executable, str(self.workspace / "score_rfml.py"), "--input", str(data_path),
            "--model", str(path), "--out", str(self.root / "score"),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("training or threshold calibration", result.stderr)
        self.assertFalse((self.root / "score").exists())


if __name__ == "__main__":
    unittest.main()
