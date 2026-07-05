"""Data loading and the frozen evaluation protocol for demandcast.

The protocol is decided once, before any model exists, and never
changed afterward:

- Forecast horizon: 15 days ahead at store x family x day grain,
  matching a twice-monthly ordering cadence.
- Backtest: four 15-day validation windows rolling back from the end
  of the data. A model trains only on days before each window.
- Metric: WAPE (total absolute error divided by total actual sales),
  reported overall and per product family, plus bias (signed error
  over actual, which shows systematic over- or under-forecasting).
- Structural zeros are masked: rows before a store's first recorded
  sale are excluded from training and evaluation, because a store
  that does not exist yet is trivially easy to "forecast".
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"

HORIZON = 15  # days
FOLDS = [  # (validation_start, validation_end), newest first
    ("2017-08-01", "2017-08-15"),
    ("2017-07-16", "2017-07-30"),
    ("2017-07-01", "2017-07-15"),
    ("2017-06-16", "2017-06-30"),
]

QUAKE_DAY = pd.Timestamp("2016-04-16")


def load_sales() -> pd.DataFrame:
    df = pd.read_csv(RAW / "train.csv", parse_dates=["date"])
    df["family"] = df["family"].astype("category")
    return df.drop(columns=["id"])


def load_oil() -> pd.DataFrame:
    """Oil prices, forward-filled onto the full calendar.

    The raw file has trading days only and 43 missing values. Forward
    fill is the honest choice: on any given day the last known price
    is exactly the information a forecaster would have had.
    """
    oil = pd.read_csv(RAW / "oil.csv", parse_dates=["date"])
    cal = pd.DataFrame({"date": pd.date_range(oil.date.min(), "2017-08-31")})
    out = cal.merge(oil, on="date", how="left")
    out["dcoilwtico"] = out["dcoilwtico"].ffill()
    return out


def load_holidays() -> pd.DataFrame:
    return pd.read_csv(RAW / "holidays_events.csv", parse_dates=["date"])


def load_stores() -> pd.DataFrame:
    return pd.read_csv(RAW / "stores.csv")


def first_sale_dates(sales: pd.DataFrame) -> pd.Series:
    """First day each store recorded any sale (opening proxy)."""
    return sales[sales.sales > 0].groupby("store_nbr").date.min()


def add_active_mask(sales: pd.DataFrame) -> pd.DataFrame:
    """Mark rows from before a store opened; they are structural zeros."""
    opened = first_sale_dates(sales).rename("opened")
    out = sales.merge(opened, on="store_nbr", how="left")
    out["active"] = out.date >= out.opened
    return out.drop(columns=["opened"])


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(actual - pred).sum() / actual.sum())


def bias(actual: np.ndarray, pred: np.ndarray) -> float:
    return float((pred - actual).sum() / actual.sum())


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    sales = add_active_mask(load_sales())
    sales.to_parquet(PROCESSED / "sales.parquet", index=False)
    print(f"{len(sales):,} rows -> sales.parquet")
    print(f"active rows: {sales.active.mean():.1%} "
          f"(the rest are pre-opening structural zeros)")


if __name__ == "__main__":
    main()
