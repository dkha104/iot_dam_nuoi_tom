"""Integrity checks for the offline data-preparation artifact; no app/hardware access."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
try:
    import prepare_aquaponic as prep
except ModuleNotFoundError:
    prep = None


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(prep, "The data preparation functions have not been implemented")

    def series(self, n=20):
        return pd.DataFrame({"value": np.arange(n, dtype=float),
                             "eligible": True, "split": "train"},
                            index=pd.date_range("2023-01-01", periods=n, freq="5min"))

    def test_minute_weights_and_end_label(self):
        d = pd.DataFrame({"created_date": ["1/1/2023 00:00"] * 3 +
                          ["1/1/2023 00:01", "1/1/2023 00:02", "1/1/2023 00:03", "1/1/2023 00:04"],
                          "id": range(7), "water_temp": [1, 1, 1, 2, 3, 4, 5],
                          "water_pH": [7] * 7, "TDS": [300] * 7})
        b = prep.aggregate(d)
        self.assertEqual(str(b.index[0]), "2023-01-01 00:05:00")
        self.assertEqual(b.iloc[0].temperature, 3)
        self.assertEqual(b.iloc[0].observed_minutes, 5)

    def test_moderately_high_ph_is_not_clipped_to_optimal_range(self):
        d = pd.DataFrame({"created_date": pd.date_range("2023-01-01", periods=100, freq="min").strftime("%m/%d/%Y %H:%M"),
                          "id": range(100), "water_temp": [25.] * 100,
                          "water_pH": [8.8] * 100, "TDS": [300] * 100})
        b = prep.add_quality(prep.aggregate(d))
        self.assertTrue(b.ph_eligible.all())
        self.assertTrue(b.ph.eq(8.8).all())

    def test_extreme_ph_is_quarantined_without_replacing_value(self):
        d = pd.DataFrame({"created_date": pd.date_range("2023-01-01", periods=100, freq="min").strftime("%m/%d/%Y %H:%M"),
                          "id": range(100), "water_temp": [25.] * 100,
                          "water_pH": [15.] * 100, "TDS": [300] * 100})
        b = prep.add_quality(prep.aggregate(d))
        self.assertFalse(b.ph_eligible.any())
        self.assertTrue(b.ph.eq(15.).all())

    def test_windows_never_cross_partition_boundary(self):
        d = self.series(); d.iloc[10:, d.columns.get_loc("split")] = "test"
        out = prep.window_arrays(d, "train", 3, (1, 2), {"mean": 0., "std": 1.})
        self.assertEqual(out["X"].shape, (6, 3, 1))
        np.testing.assert_array_equal(out["X"][0, :, 0], [0, 1, 2])
        np.testing.assert_array_equal(out["y_raw"][0], [3, 4])
        self.assertLess(out["target_times"][-1, -1], "2023-01-01T00:50:00")

    def test_windows_do_not_bridge_missing_or_reviewed_bin(self):
        d = self.series(); d.loc[d.index[5], "eligible"] = False
        out = prep.window_arrays(d, "train", 3, (1, 2), {"mean": 0., "std": 1.})
        self.assertEqual(len(out["X"]), 11)
        self.assertNotIn("2023-01-01T00:25:00", out["input_times"].flatten())
        self.assertNotIn("2023-01-01T00:25:00", out["target_times"].flatten())

    def test_windows_reject_nonuniform_time_axis(self):
        d = self.series().drop(pd.Timestamp("2023-01-01 00:25"))
        with self.assertRaises(ValueError):
            prep.window_arrays(d, "train", 3, (1, 2), {"mean": 0., "std": 1.})

    def test_scaler_fits_only_eligible_train_values(self):
        d = self.series(5)
        d["value"] = [1., 3., 999., 10000., 20000.]
        d["eligible"] = [True, True, False, True, True]
        d["split"] = ["train", "train", "train", "validation", "test"]
        scaler = prep.fit_scaler(d)
        self.assertEqual(scaler["mean"], 2.)
        self.assertEqual(scaler["std"], 1.)
        self.assertEqual(scaler["count"], 2)

    def test_output_refuses_existing_directory_and_keeps_contents(self):
        # Leave the fixture on disk: the user prohibits automatic deletion.
        directory = Path(tempfile.mkdtemp(prefix="aquaponic-preservation-check-"))
        marker = directory / "keep.txt"
        marker.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prep.create_output(directory)
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
