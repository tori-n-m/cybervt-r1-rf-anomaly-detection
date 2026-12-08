"""Format-fixture checks for the 2018 HDF5 adapter, without claiming dataset results."""

import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from radioml_2018 import prepare
from rfml_features import extract_features
from rfml_model import fit_models, score_iq


class RadioML2018Checks(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(__file__).resolve().parents[1]
        (self.workspace / "results").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="hdf5-check-", dir=self.workspace / "results")
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to((self.workspace / "results").resolve()))

    def tearDown(self):
        self.temporary.cleanup()

    def make_fixture(self):
        source = self.root / "format-fixture.h5"
        rng = np.random.default_rng(15)
        values = rng.normal(size=(80, 1024, 2)).astype(np.float32)
        labels = np.zeros((80, 2), dtype=np.float32)
        labels[:40, 0] = 1
        labels[40:, 1] = 1
        with h5py.File(source, "w") as archive:
            archive["X"] = values
            archive["Y"] = labels
            archive["Z"] = np.full((80, 1), 10)
        return source, values

    def options(self, source, name="selected.npz"):
        return SimpleNamespace(source=source, out=self.root / name, class_indices=[0, 1],
                               snrs=[10], limit_per_cell=20, seed=42,
                               cache_directory=self.root / "cache")

    def test_selects_short_subset_and_preserves_original_row_ids(self):
        source, values = self.make_fixture()
        data = prepare(self.options(source))
        self.assertEqual(data["iq"].shape, (40, 1024))
        self.assertEqual(set(data["modulation"]), {"class_00", "class_01"})
        for identifier, iq in zip(data["ids"], data["iq"]):
            row = int(identifier.split("row-")[1])
            np.testing.assert_array_equal(iq, values[row, :, 0] + 1j * values[row, :, 1])
        self.assertEqual(extract_features(data["iq"]).shape, (40, 17))
        model = fit_models(data["iq"][:24], data["iq"][24:32], 42, 0.05)
        scores, alerts = score_iq(model, data["iq"][32:])
        self.assertEqual(model["window_samples"], 1024)
        self.assertEqual(len(alerts["isolation_forest"]), 8)
        self.assertTrue(np.isfinite(scores["isolation_forest"]).all())

    def test_streamed_archive_ignores_member_paths_and_reuses_completed_cache(self):
        source, _ = self.make_fixture()
        packed = self.root / "fixture.tar.gz"
        payload = source.read_bytes()
        with tarfile.open(packed, "w:gz") as archive:
            member = tarfile.TarInfo("../../outside.h5")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        first = prepare(self.options(packed))
        second = prepare(self.options(packed, "second.npz"))
        np.testing.assert_array_equal(first["iq"], second["iq"])
        self.assertEqual(len(list((self.root / "cache").glob("*.h5"))), 1)
        self.assertFalse((self.root / "outside.h5").exists())

        marker, = (self.root / "cache").glob("*.json")
        marker.unlink()
        recovered = prepare(self.options(packed, "recovered.npz"))
        np.testing.assert_array_equal(first["iq"], recovered["iq"])
        self.assertTrue(marker.is_file())

    def test_incomplete_or_ambiguous_archive_is_not_cached(self):
        source, _ = self.make_fixture()
        packed = self.root / "fixture.tar.gz"
        with tarfile.open(packed, "w:gz") as archive:
            archive.add(source, arcname="a.h5")
        packed.write_bytes(packed.read_bytes()[:-8])
        with self.assertRaises(EOFError):
            prepare(self.options(packed))
        self.assertEqual(list((self.root / "cache").iterdir()), [])

        with tarfile.open(packed, "w:gz") as archive:
            archive.add(source, arcname="a.h5")
            archive.add(source, arcname="b.h5")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            prepare(self.options(packed))
        self.assertEqual(list((self.root / "cache").iterdir()), [])

    def test_incomplete_download_and_invalid_labels_are_rejected(self):
        source, _ = self.make_fixture()
        incomplete = self.root / "Unconfirmed.crdownload"
        incomplete.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "Chrome"):
            prepare(self.options(incomplete))
        with h5py.File(source, "r+") as archive:
            archive["Y"][0, :] = 1
        with self.assertRaisesRegex(ValueError, "one-hot"):
            prepare(self.options(source))
        self.assertFalse((self.root / "selected.npz").exists())

    def test_preparation_training_and_replay_commands(self):
        source, _ = self.make_fixture()
        packed = self.root / "workflow-fixture.tar.gz"
        with tarfile.open(packed, "w:gz") as archive:
            archive.add(source, arcname="fixture.h5")
        prepared = self.root / "prepared.npz"
        experiment = self.root / "experiment"
        replay = self.root / "replay"
        commands = (
            ("radioml_2018.py", "--source", packed, "--out", prepared, "--cache-directory",
             self.root / "cache", "--class-indices", "0", "1", "--snrs", "10", "--limit-per-cell", "20"),
            ("run_rfml.py", "--data", prepared, "--out", experiment),
            ("score_rfml.py", "--input", experiment / "demo-input.npz", "--model",
             experiment / "model.joblib", "--out", replay),
        )
        for script, *args in commands:
            result = subprocess.run([sys.executable, str(self.workspace / script), *map(str, args)],
                                    cwd=self.workspace, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["source"]["source_kind"], "RadioML 2018.01A")
        self.assertTrue((replay / "scores.csv").is_file())


if __name__ == "__main__":
    unittest.main()
