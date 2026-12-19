from __future__ import annotations

import csv
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "benchmarks" / "dem3d" / "ship_ice_validation" / "mt_uikku_level_ice.csv"


class MTUikkuReferenceDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with REFERENCE.open(newline="", encoding="utf-8") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_published_level_ice_cases_are_present(self):
        self.assertEqual(
            [row["test_id"] for row in self.rows],
            ["103", "104", "205", "206", "301", "302", "303", "401", "402", "403"],
        )
        self.assertTrue(all(row["ice_type"] == "level" for row in self.rows))
        self.assertTrue(all(float(row["ice_thickness_m"]) > 0 for row in self.rows))
        self.assertTrue(all(float(row["experimental_reference_table8_kN"]) > 0 for row in self.rows))

    def test_published_force_statistics_and_formula_baselines_are_transcribed(self):
        by_id = {row["test_id"]: row for row in self.rows}
        self.assertEqual(float(by_id["103"]["measured_mean_resistance_table3_kN"]), 480.0)
        self.assertEqual(float(by_id["103"]["experimental_reference_table8_kN"]), 470.0)
        self.assertEqual(float(by_id["103"]["lindqvist_prediction_kN"]), 320.0)
        self.assertEqual(float(by_id["303"]["jeong_prediction_kN"]), 961.0)
        self.assertEqual(float(by_id["402"]["keinonen_prediction_kN"]), 526.0)

    def test_table3_last_three_level_rows_and_channel_series(self):
        with REFERENCE.with_name("mt_uikku_channel.csv").open(newline="", encoding="utf8") as f:
            channel = list(csv.DictReader(f))
        self.assertEqual([row["test_id"] for row in channel], ["304","305","306","404","405","406"])
        self.assertEqual([r["test_id"] for r in channel if r["coverage_relation"]=="greater_than"], ["306"])
        self.assertEqual([float(r["coverage_fraction"]) for r in channel], [.4,.4,.9,.4,.4,.4])
        expected = {401:(150,56,350,8),402:(290,84,590,48),403:(390,120,720,84),
                    304:(220,65,420,60),305:(120,31,210,40),306:(210,65,430,40),
                    404:(98,22,175,30),405:(81,25,160,19),406:(69,25,140,5)}
        for row in self.rows+channel:
            values = tuple(float(row[key]) for key in (
                "measured_mean_resistance_table3_kN", "measured_std_kN",
                "measured_max_kN", "measured_min_kN"))
            mean,sd,high,low=values
            self.assertTrue(0<=low<mean<high and sd>0)
            if int(row["test_id"]) in expected:
                self.assertEqual(values, expected[int(row["test_id"])])


if __name__ == "__main__":
    unittest.main()
