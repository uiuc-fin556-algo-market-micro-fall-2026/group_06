"""Regression tests for stock-data preparation and aggregation."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from prepare_data import (
    build_market_daily,
    build_market_monthly,
    build_monthly,
    build_return_matrix,
    load_daily,
    prepare,
)


SOURCE_COLUMNS = [
    "PERMNO", "HdrCUSIP", "Ticker", "PERMCO", "DlyCalDt", "DlyPrc",
    "DlyPrcFlg", "DlyCap", "DlyRet", "DlyRetx", "DlyRetMissFlg",
    "DlyRetDurFlg", "DlyOrdDivAmt", "DlyFacPrc", "DlyVol", "DlyClose",
    "DlyLow", "DlyHigh", "DlyBid", "DlyAsk", "DlyOpen", "DlyPrcVol",
    "DisDivAmt", "DisFacPr", "sprtrn",
]


def sample_rows():
    """Return a balanced two-security panel with two trading dates."""
    rows = []
    for permno, ticker, returns, price_returns in (
        ("10001", "AAA", (0.10, -0.10), (0.09, -0.09)),
        ("10002", "BBB", (0.02, 0.03), (0.02, 0.03)),
    ):
        for day, date in enumerate(("2024-01-30", "2024-01-31")):
            price = 100 - 10 * day
            volume = 10 + 10 * day
            rows.append({
                "PERMNO": permno,
                "HdrCUSIP": "00123456",
                "Ticker": ticker,
                "PERMCO": "20001" if ticker == "AAA" else "20002",
                "DlyCalDt": date,
                "DlyPrc": price,
                "DlyPrcFlg": "TR",
                "DlyCap": 1000 - 100 * day,
                "DlyRet": returns[day],
                "DlyRetx": price_returns[day],
                "DlyRetMissFlg": "NA",
                "DlyRetDurFlg": "D1",
                "DlyOrdDivAmt": 0,
                "DlyFacPrc": 1,
                "DlyVol": volume,
                "DlyClose": price,
                "DlyLow": price - 1,
                "DlyHigh": price + 1,
                "DlyBid": price - 0.01,
                "DlyAsk": price + 0.01,
                "DlyOpen": price,
                "DlyPrcVol": price * volume,
                "DisDivAmt": "",
                "DisFacPr": "",
                "sprtrn": 0.01 if day == 0 else -0.02,
            })
    return rows


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.source = Path(self.temporary_directory.name) / "source.csv"

    def write_rows(self, rows=None, columns=None):
        if rows is None:
            rows = sample_rows()
        if columns is None:
            columns = SOURCE_COLUMNS
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return self.source

    def load_rows(self, rows=None, columns=None):
        return load_daily(self.write_rows(rows, columns))

    def test_preparation_exports_reproducible_files_without_changing_source(self):
        source = self.write_rows()
        original_bytes = source.read_bytes()
        original_hash = hashlib.sha256(original_bytes).hexdigest()
        output_dir = Path(self.temporary_directory.name) / "processed"
        report = prepare(source, output_dir)
        expected_rows = {
            "daily.csv": 4,
            "returns_daily.csv": 2,
            "monthly.csv": 2,
            "returns_monthly.csv": 1,
            "market_daily.csv": 2,
            "market_monthly.csv": 1,
        }
        expected_files = set(expected_rows) | {"quality_report.json"}
        self.assertEqual({path.name for path in output_dir.iterdir()}, expected_files)
        for name, row_count in expected_rows.items():
            with self.subTest(file=name):
                self.assertEqual(len(pd.read_csv(output_dir / name)), row_count)
                self.assertEqual(report["outputs"][name]["rows"], row_count)
        saved_report = json.loads((output_dir / "quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_report, report)
        self.assertEqual(report["source_sha256"], original_hash)
        self.assertTrue(report["source_unchanged"])
        self.assertEqual(source.read_bytes(), original_bytes)
        first_outputs = {name: (output_dir / name).read_bytes() for name in expected_files}
        second_report = prepare(source, output_dir)
        self.assertEqual(second_report, report)
        self.assertEqual(
            {name: (output_dir / name).read_bytes() for name in expected_files},
            first_outputs,
        )
        self.assertEqual(source.read_bytes(), original_bytes)

    def test_invalid_source_fails_before_creating_output_directory(self):
        rows = sample_rows()
        rows.append(rows[0].copy())
        source = self.write_rows(rows)
        output_dir = Path(self.temporary_directory.name) / "invalid_outputs"
        self.assertFalse(output_dir.exists())
        with self.assertRaises(ValueError):
            prepare(source, output_dir)
        self.assertFalse(output_dir.exists())

    def test_preserves_available_return_flag_and_optional_blanks(self):
        daily = self.load_rows()
        self.assertEqual(len(daily), 4)
        self.assertTrue(daily["return_missing_flag"].eq("NA").all())
        self.assertTrue(daily["distribution_dividend"].isna().all())
        self.assertTrue(daily["distribution_price_factor"].isna().all())
        self.assertTrue(daily["header_cusip"].eq("00123456").all())
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(daily["date"]))

    def test_monthly_returns_compound_and_keep_distinct_return_definitions(self):
        monthly = build_monthly(self.load_rows())
        self.assertEqual(len(monthly), 2)
        aaa = monthly.loc[monthly["ticker"].eq("AAA")].iloc[0]
        self.assertEqual(aaa["month"], "2024-01")
        self.assertAlmostEqual(aaa["return_total"], -0.01, places=12)
        self.assertAlmostEqual(aaa["return_price"], -0.0081, places=12)
        self.assertEqual(aaa["observations"], 2)

    def test_monthly_stocks_use_last_observation_and_volume_is_additive(self):
        monthly = build_monthly(self.load_rows())
        aaa = monthly.loc[monthly["ticker"].eq("AAA")].iloc[0]
        self.assertEqual(pd.Timestamp(aaa["first_trading_date"]), pd.Timestamp("2024-01-30"))
        self.assertEqual(pd.Timestamp(aaa["last_trading_date"]), pd.Timestamp("2024-01-31"))
        self.assertEqual(aaa["price_month_end"], 90)
        self.assertEqual(aaa["market_cap_thousands_month_end"], 900)
        self.assertEqual(aaa["volume_total"], 30)

    def test_month_boundary_keeps_each_month_separate(self):
        rows = sample_rows()
        for row in rows:
            if row["DlyCalDt"] == "2024-01-31":
                row["DlyCalDt"] = "2024-02-01"
        monthly = build_monthly(self.load_rows(rows))
        aaa = monthly.loc[monthly["ticker"].eq("AAA")].sort_values("month")
        self.assertEqual(len(monthly), 4)
        self.assertEqual(aaa["month"].tolist(), ["2024-01", "2024-02"])
        self.assertAlmostEqual(aaa.iloc[0]["return_total"], 0.10)
        self.assertAlmostEqual(aaa.iloc[1]["return_total"], -0.10)
        self.assertEqual(aaa["observations"].tolist(), [1, 1])

    def test_market_observations_are_deduplicated_before_compounding(self):
        market = build_market_daily(self.load_rows())
        self.assertEqual(list(market.columns), ["date", "market_return_price"])
        self.assertEqual(len(market), 2)
        self.assertEqual(market["date"].nunique(), 2)
        self.assertAlmostEqual((1 + market["market_return_price"]).prod() - 1, -0.0102, places=12)
        monthly = build_market_monthly(market)
        self.assertEqual(len(monthly), 1)
        self.assertEqual(monthly.iloc[0]["observations"], 2)
        self.assertAlmostEqual(monthly.iloc[0]["market_return_price"], -0.0102, places=12)

    def test_return_matrices_preserve_total_returns_and_period_order(self):
        daily = self.load_rows()
        matrix = build_return_matrix(daily)
        self.assertEqual(list(matrix.columns), ["date", "AAA", "BBB"])
        self.assertEqual(len(matrix), 2)
        self.assertTrue(matrix["date"].is_monotonic_increasing)
        self.assertAlmostEqual(matrix.iloc[0]["AAA"], 0.10)
        self.assertAlmostEqual(matrix.iloc[1]["BBB"], 0.03)
        monthly_matrix = build_return_matrix(build_monthly(daily), period_column="month")
        self.assertEqual(list(monthly_matrix.columns), ["month", "AAA", "BBB"])
        self.assertEqual(monthly_matrix.iloc[0]["month"], "2024-01")
        self.assertAlmostEqual(monthly_matrix.iloc[0]["AAA"], -0.01, places=12)

    def test_shuffled_input_produces_identical_daily_and_monthly_tables(self):
        expected = self.load_rows()
        shuffled = self.load_rows(list(reversed(sample_rows())))
        pd.testing.assert_frame_equal(expected, shuffled)
        pd.testing.assert_frame_equal(build_monthly(expected), build_monthly(shuffled))

    def test_preserves_source_return_across_a_split(self):
        rows = sample_rows()
        rows[0]["DlyPrc"] = 400
        rows[1]["DlyPrc"] = 103
        rows[1]["DlyFacPrc"] = 4
        rows[1]["DlyRet"] = 0.03
        rows[1]["DlyRetx"] = 0.03
        daily = self.load_rows(rows)
        split = daily.loc[daily["ticker"].eq("AAA")].iloc[1]
        self.assertAlmostEqual(split["return_total"], 0.03)
        self.assertEqual(split["price_adjustment_factor"], 4)
        self.assertNotAlmostEqual(split["return_total"], 103 / 400 - 1)

    def test_exact_total_loss_is_valid_and_compounds_to_total_loss(self):
        rows = sample_rows()
        rows[1]["DlyRet"] = -1
        rows[1]["DlyRetx"] = -1
        monthly = build_monthly(self.load_rows(rows))
        aaa = monthly.loc[monthly["ticker"].eq("AAA")].iloc[0]
        self.assertEqual(aaa["return_total"], -1)
        self.assertEqual(aaa["return_price"], -1)

    def test_rejects_duplicate_security_date(self):
        rows = sample_rows()
        rows.append(rows[0].copy())
        with self.assertRaises(ValueError):
            self.load_rows(rows)

    def test_rejects_missing_or_invalid_required_numeric_values(self):
        for value in ("", "not-a-number", "inf"):
            with self.subTest(value=value):
                rows = sample_rows()
                rows[0]["DlyRet"] = value
                with self.assertRaises(ValueError):
                    self.load_rows(rows)

    def test_rejects_return_below_total_loss(self):
        for column in ("DlyRet", "DlyRetx", "sprtrn"):
            with self.subTest(column=column):
                rows = sample_rows()
                rows[0][column] = -1.01
                with self.assertRaises(ValueError):
                    self.load_rows(rows)

    def test_rejects_conflicting_market_return_on_same_date(self):
        rows = sample_rows()
        rows[2]["sprtrn"] = 0.04
        with self.assertRaises(ValueError):
            self.load_rows(rows)

    def test_rejects_incomplete_shared_date_panel(self):
        with self.assertRaises(ValueError):
            self.load_rows(sample_rows()[:-1])

    def test_rejects_ticker_change_within_a_security(self):
        rows = sample_rows()
        rows[1]["Ticker"] = "NEW"
        with self.assertRaises(ValueError):
            self.load_rows(rows)

    def test_rejects_one_ticker_for_multiple_securities(self):
        rows = sample_rows()
        for row in rows:
            row["Ticker"] = "AAA"
        with self.assertRaises(ValueError):
            self.load_rows(rows)

    def test_rejects_missing_source_column(self):
        columns = [column for column in SOURCE_COLUMNS if column != "DlyFacPrc"]
        with self.assertRaises(ValueError):
            self.load_rows(columns=columns)

    def test_rejects_invalid_calendar_date(self):
        rows = sample_rows()
        rows[0]["DlyCalDt"] = "2024-02-30"
        with self.assertRaises(ValueError):
            self.load_rows(rows)


if __name__ == "__main__":
    unittest.main()
