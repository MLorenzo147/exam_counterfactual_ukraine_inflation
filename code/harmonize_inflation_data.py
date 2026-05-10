#!/usr/bin/env python3
"""
Harmonize repository inflation datasets for counterfactual analysis.

Inputs
------
- data_ecb_hicp_panel.csv        (monthly y/y inflation rates, %)
- data_ukraine_cpi_raw.csv       (monthly CPI index, previous month = 100)

Outputs
-------
- data_ukraine_inflation_yoy.csv
- data_inflation_panel_harmonized.csv
- data_inflation_panel_harmonized_common_sample.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_ecb_panel(csv_path: Path) -> pd.DataFrame:
    """Load ECB y/y inflation panel from local CSV."""
    ecb = pd.read_csv(csv_path)

    if "TIME_PERIOD" not in ecb.columns:
        raise ValueError(f"ECB file must contain TIME_PERIOD. Columns: {list(ecb.columns)}")

    ecb["TIME_PERIOD"] = pd.to_datetime(ecb["TIME_PERIOD"], errors="coerce")
    ecb = ecb.dropna(subset=["TIME_PERIOD"]).copy()
    ecb["TIME_PERIOD"] = ecb["TIME_PERIOD"].dt.to_period("M").dt.to_timestamp(how="start")

    value_cols = [c for c in ecb.columns if c != "TIME_PERIOD"]
    for col in value_cols:
        ecb[col] = pd.to_numeric(ecb[col], errors="coerce")

    ecb = ecb.sort_values("TIME_PERIOD").drop_duplicates(subset=["TIME_PERIOD"], keep="last")
    return ecb.set_index("TIME_PERIOD")


def load_ua_prev_month_index(csv_path: Path) -> pd.Series:
    """Load Ukraine CPI index (prev month = 100) from local CSV."""
    raw = pd.read_csv(csv_path, dtype=str)

    required = {"TIME_PERIOD", "OBS_VALUE"}
    if not required.issubset(raw.columns):
        raise ValueError(f"UA file must contain {required}. Columns: {list(raw.columns)}")

    ua = raw[["TIME_PERIOD", "OBS_VALUE"]].copy()
    ua["TIME_PERIOD"] = ua["TIME_PERIOD"].astype(str).str.strip()
    ua = ua[ua["TIME_PERIOD"].str.match(r"^\d{4}-M\d{2}$", na=False)].copy()

    ua["TIME_PERIOD"] = pd.to_datetime(
        ua["TIME_PERIOD"].str.replace(r"^(\d{4})-M(\d{2})$", r"\1-\2-01", regex=True),
        errors="coerce",
    )

    ua["OBS_VALUE"] = pd.to_numeric(
        ua["OBS_VALUE"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )

    ua = ua.dropna(subset=["TIME_PERIOD", "OBS_VALUE"]).sort_values("TIME_PERIOD")
    out = ua.set_index("TIME_PERIOD")["OBS_VALUE"].groupby(level=0).last()
    out.name = "UA_IDX_PREV_MONTH_100"
    return out


def ua_prev_month_index_to_yoy(idx_prev_month_100: pd.Series) -> pd.Series:
    """Convert UA CPI index (prev month = 100) into y/y inflation rate (%)."""
    monthly_factor = idx_prev_month_100.astype(float) / 100.0
    yoy_factor = monthly_factor.rolling(12, min_periods=12).apply(np.prod, raw=True)
    yoy = (yoy_factor - 1.0) * 100.0
    yoy.name = "UA"
    return yoy


def harmonize_panel(
    ecb_csv: Path,
    ua_csv: Path,
    start: str | None = None,
    end: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build harmonized monthly inflation panel (ECB + UA y/y)."""
    ecb_panel = load_ecb_panel(ecb_csv)
    ua_idx = load_ua_prev_month_index(ua_csv)
    ua_yoy = ua_prev_month_index_to_yoy(ua_idx)

    panel = ecb_panel.join(ua_yoy, how="left")

    if start is not None:
        panel = panel.loc[pd.Timestamp(start):]
        ua_yoy = ua_yoy.loc[pd.Timestamp(start):]
    if end is not None:
        panel = panel.loc[:pd.Timestamp(end)]
        ua_yoy = ua_yoy.loc[:pd.Timestamp(end)]

    full_index = pd.date_range(panel.index.min(), panel.index.max(), freq="MS")
    panel = panel.reindex(full_index)
    panel.index.name = "TIME_PERIOD"

    return panel, ua_yoy


def save_outputs(
    panel: pd.DataFrame,
    ua_yoy: pd.Series,
    output_dir: Path,
    panel_name: str = "data_inflation_panel_harmonized.csv",
    ua_name: str = "data_ukraine_inflation_yoy.csv",
    common_name: str = "data_inflation_panel_harmonized_common_sample.csv",
) -> None:
    """Write harmonized datasets to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    ua_out = ua_yoy.to_frame(name="UA")
    ua_out.index.name = "TIME_PERIOD"

    panel_out_path = output_dir / panel_name
    ua_out_path = output_dir / ua_name
    common_out_path = output_dir / common_name

    panel.to_csv(panel_out_path)
    ua_out.to_csv(ua_out_path)
    panel.dropna().to_csv(common_out_path)

    print("Harmonization completed.")
    print(f"- Panel output: {panel_out_path}")
    print(f"- UA y/y output: {ua_out_path}")
    print(f"- Common-sample output: {common_out_path}")
    print(f"- Panel sample: {panel.index.min().date()} -> {panel.index.max().date()} ({len(panel)} rows)")
    print(f"- UA non-null rows in panel: {int(panel['UA'].notna().sum())}")
    print(f"- Common-sample rows: {int(panel.dropna().shape[0])}")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    csv_root = script_dir / "csv"
    if not csv_root.exists():
        csv_root = script_dir.parent / "csv"

    external_data_dir = csv_root / "external_data"
    if not external_data_dir.exists():
        external_data_dir = csv_root

    output_dir = csv_root / "outputs"
    if not output_dir.exists():
        output_dir = csv_root

    parser = argparse.ArgumentParser(description="Harmonize ECB and Ukraine inflation datasets.")
    parser.add_argument(
        "--ecb-csv",
        type=Path,
        default=external_data_dir / "data_ecb_hicp_panel.csv",
        help="Path to ECB HICP panel CSV.",
    )
    parser.add_argument(
        "--ua-csv",
        type=Path,
        default=external_data_dir / "data_ukraine_cpi_raw.csv",
        help="Path to Ukraine raw CPI CSV (prev month = 100).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_dir,
        help="Directory where harmonized CSV files are written.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Optional start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Optional end date (YYYY-MM-DD).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    panel, ua_yoy = harmonize_panel(
        ecb_csv=args.ecb_csv,
        ua_csv=args.ua_csv,
        start=args.start,
        end=args.end,
    )
    save_outputs(panel=panel, ua_yoy=ua_yoy, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
