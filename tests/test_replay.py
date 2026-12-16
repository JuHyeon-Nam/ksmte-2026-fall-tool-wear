"""Validation, end-to-end demo and input checks for the frozen research code."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from predict_current import CurrentModel, load_features
from run_replay import (
    check_reference_ids,
    check_splits,
    compare_probabilities,
    replay,
    smooth_by_run,
    verify_bundle,
)


class ValidationTests(unittest.TestCase):
    def test_repeated_id_with_159_rows_is_rejected(self):
        ids = list(range(158)) + [0]
        with self.assertRaisesRegex(ValueError, "unique"):
            check_reference_ids([{"index": str(i)} for i in ids], set(range(224)))

    def test_other_159_test_holes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "archived evaluation"):
            check_reference_ids([{"index": str(i)} for i in range(159)], set(range(224)))

    def test_overlapping_splits_are_rejected(self):
        meta = {"FIT": list(range(392)), "CAL": list(range(391, 447))}
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_splits(meta, np.arange(672))

    def test_probabilities_must_be_finite_and_match(self):
        p = np.array([[0.1, 0.6, 0.3]])
        for bad in (p + 0.01, p * np.nan, p[0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_probabilities(p, bad, "test")

    def test_changed_file_fails_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data").mkdir()
            (root / "data/features672.npz").write_bytes(b"changed file")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_bundle(root)

    def test_new_run_resets_even_for_interleaved_input(self):
        p = np.array([[0.99, 0.005, 0.005], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8]])
        rows = {1: {"run": "A"}, 2: {"run": "A"}, 3: {"run": "B"}}
        result, counts = smooth_by_run(p, {1: 0, 2: 1, 3: 2}, rows, [2, 3, 1], 0.7)
        self.assertEqual(counts, {"A": 2, "B": 1})
        self.assertEqual(result.argmax(axis=1).tolist(), [0, 2, 0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.ids = load_features(ROOT / "data/demo_features.npz")
        cls.model = CurrentModel()

    def test_inconsistent_ids_rejected_before_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "input.npz"
            for bad in (self.ids[:1], self.ids[:, None], self.ids * 0, self.ids.astype(float)):
                np.savez(file, **self.x, indices=bad)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_features(file)

    def test_single_and_batch_agree(self):
        batch = self.model.predict(self.x)["probabilities"]
        individual = [
            self.model.predict({k: v[i] for k, v in self.x.items()})["probabilities"][0]
            for i in range(len(self.ids))
        ]
        np.testing.assert_allclose(batch, individual, atol=1e-11, rtol=0)

    def test_nonfinite_and_incomplete_features_rejected(self):
        for bad in (np.full((4, 384), np.nan), self.x["manual384"][:1]):
            with self.assertRaises(ValueError):
                self.model.predict({**self.x, "manual384": bad})
        with self.assertRaises(ValueError):
            self.model.predict({k: v for k, v in self.x.items() if k != "late_echo"})

    def test_demo_checks_predictions_including_one_known_error(self):
        demo = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/run_demo.py")],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"verification": "PASS"', demo.stdout)
        self.assertEqual(demo.stdout.count("False"), 1)

    def test_cli_indices_and_predictions(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/predict_current.py"),
                "--features",
                str(ROOT / "data/demo_features.npz"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(proc.stdout)
        self.assertEqual(result["indices"], self.ids.tolist())
        self.assertEqual(result["stage"], [0, 1, 2, 1])


@unittest.skipUnless(os.environ.get("KSMTE_BUNDLE"), "requires private replay bundle")
class FullReplayTests(unittest.TestCase):
    def test_archived_results(self):
        with tempfile.TemporaryDirectory() as out:
            result = replay(Path(os.environ["KSMTE_BUNDLE"]), Path(out))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["current_correct"], 150)
        self.assertEqual(result["sequential_correct"], 154)
        groups = result["breakdown"]
        self.assertEqual(groups["tool"]["tool1"]["delta"], 5)
        self.assertEqual(groups["tool"]["tool2"]["delta"], -1)
        self.assertEqual(groups["reference"]["2"]["sequential_correct"], 35)
        self.assertEqual(groups["direct_photo"]["True"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
