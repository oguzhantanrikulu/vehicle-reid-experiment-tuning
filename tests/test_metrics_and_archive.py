import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval_metrics import evaluate


class RetrievalProtocolTests(unittest.TestCase):
    def test_camera_filtered_galleries_with_different_lengths(self):
        # q1 removes two gallery entries, q2 removes one. Both retain a match.
        distances = [[0, 0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0, 0.1]]
        cmc, mean_ap = evaluate(distances, [1, 2], [1, 1, 1, 2, 2], [0, 0], [0, 0, 1, 0, 1])
        np.testing.assert_allclose(cmc, np.ones(5))
        self.assertAlmostEqual(mean_ap, 1.0)

    def test_average_precision_counts_all_relevant_items(self):
        # Relevant ranks 2 and 4: AP = (1/2 + 2/4) / 2.
        cmc, mean_ap = evaluate([[0, 1, 2, 3]], [7], [8, 7, 9, 7], [0], [1, 1, 1, 2])
        np.testing.assert_allclose(cmc, [0, 1, 1, 1])
        self.assertAlmostEqual(mean_ap, 0.5)

    def test_vehicleid_dispatch_does_not_remove_same_camera(self):
        args = ([[0, 1]], [1], [1, 2], [0], [0, 0])
        cmc, mean_ap = evaluate(*args, protocol="vehicleID")
        np.testing.assert_allclose(cmc, [1, 1])
        self.assertAlmostEqual(mean_ap, 1.0)
        with self.assertRaises(ValueError):
            evaluate(*args, protocol="veri")

    def test_unmatched_queries_are_excluded(self):
        cmc, mean_ap = evaluate([[0, 1], [1, 0]], [1, 999], [1, 2], [0, 0], [1, 1])
        np.testing.assert_allclose(cmc, [1, 1])
        self.assertAlmostEqual(mean_ap, 1.0)

    def test_invalid_inputs_and_unknown_protocol_are_rejected(self):
        base = ([[0, 1]], [1], [1, 2], [0], [1, 1])
        for kw in [{"max_rank": 0}, {"protocol": "unknown"}]:
            with self.assertRaises(ValueError):
                evaluate(*base, **kw)
        for matrix in [[], [[float("nan"), 1]], [[0, 1, 2]]]:
            with self.assertRaises(ValueError):
                evaluate(matrix, *base[1:])

    def test_tied_distances_use_stable_gallery_order(self):
        cmc, mean_ap = evaluate([[0, 0]], [1], [2, 1], [0], [1, 1])
        np.testing.assert_allclose(cmc, [0, 1])
        self.assertAlmostEqual(mean_ap, 0.5)


class ArchiveTests(unittest.TestCase):
    def test_all_preserved_logs_match_reference_table(self):
        spec = importlib.util.spec_from_file_location("parse_logs", ROOT / "scripts/parse_logs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        content, count = module.render_csv()
        archived = list(csv.reader((ROOT / "results.csv").read_text().splitlines()))
        self.assertEqual(list(csv.reader(content.splitlines())), archived)
        self.assertGreater(count, 0)

    def test_default_is_read_only_and_output_cannot_replace_a_file(self):
        before = (ROOT / "results.csv").read_bytes()
        result = subprocess.run([sys.executable, str(ROOT / "scripts/parse_logs.py")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no files were written", result.stdout)
        self.assertEqual((ROOT / "results.csv").read_bytes(), before)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "existing.csv"
            output.write_text("preserve")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/parse_logs.py"), "--output", str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
