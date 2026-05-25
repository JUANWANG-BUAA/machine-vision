"""Runner workflow tests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from runner import RunSettings, run
from runner.common import parse_distance_m


ROOT = Path(__file__).resolve().parents[1]


class RunnerWorkflowTest(unittest.TestCase):
    def test_parse_distance_from_filename(self):
        self.assertAlmostEqual(parse_distance_m("d050_001.jpg"), 0.50)
        self.assertAlmostEqual(parse_distance_m("sample_d1.20m_a.jpg"), 1.20)
        self.assertAlmostEqual(parse_distance_m("sample_d750mm_a.jpg"), 0.75)
        self.assertIsNone(parse_distance_m("untagged.jpg"))

    def test_folder_workflow_writes_summary_and_details(self):
        image_patterns = [
            str(ROOT / "data" / "real_distance" / "d050_001.jpg"),
            str(ROOT / "data" / "real_distance" / "d070_001.jpg"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run(RunSettings(
                task="folder",
                output_dir=tmp,
                image_patterns=image_patterns,
                save_debug_images=False,
                make_plot=False,
                config_overrides={
                    "tag": {"target_ids": None},
                    "selection": {"max_tags": None},
                },
            ))

            summary_path = Path(tmp) / "summary.json"
            details_path = Path(tmp) / "details.csv"
            self.assertTrue(summary_path.exists())
            self.assertTrue(details_path.exists())

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["images"], 2)
            self.assertEqual(summary["detected"], 2)
            self.assertEqual(summary["valid_labels"], 2)

            with details_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["detected"] == "True" for row in rows))


if __name__ == "__main__":
    unittest.main()
