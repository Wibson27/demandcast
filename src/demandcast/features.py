"""Feature engineering for demandcast.

The contract: the model forecasts up to 15 days ahead, so every
feature must be knowable 15 days before the target date. That means:

- sales lags start at 16 days (lag 15 would leak for the last day of
  the horizon), with weekday-aligned lags at 21, 28, 35 and 42 days;
- rolling means are computed over windows that END at lag 16;
- the oil price enters at its lag-16 value, because the future price
  is unknown at forecast time;
- promotion status on the target date is allowed, because promotion
  plans are set in advance;
- calendar features are known forever in advance.

The earthquake weeks get explicit event flags. Their job is to let
the model treat April-May 2016 as a labeled exception instead of
absorbing the surge into ordinary April seasonality.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"

LAGS = [16, 21, 28, 35, 42]

CATEGORICAL = ["family", "store_nbr", "store_state"]

NUMERIC = (
    [f"lag{l}" for l in LAGS]
    + ["rmean7", "rmean28", "samedow4", "trend",
       "dow", "dom", "month", "days_to_eom", "dec_day",
       "days_to_holiday", "days_since_holiday",
       "onpromotion", "oil_lag16",
       "quake_week", "quake_month", "quake_pichincha"]
)

TARGET = "sales"


def national_holiday_dates() -> pd.DatetimeIndex:
    """Dates that behaved like national celebrations.

    Transferred originals are excluded (they behave like normal days);
    Transfer rows are the days the celebration actually happened.
    Terremoto events are excluded here because the quake gets its own
    flags.
    """
    hol = D.load_holidays()
    keep = hol[
        (hol.locale == "National")
        & (~hol.transferred)
        & (hol.type.isin(["Holiday", "Additional", "Bridge", "Transfer", "Event"]))
        & (~hol.description.str.contains("Terremoto"))
    ]
    return pd.DatetimeIndex(sorted(keep.date.unique()))


def build_features() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "sales.parquet")
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    g = df.groupby(["store_nbr", "family"], observed=True)["sales"]
    for lag in LAGS:
        df[f"lag{lag}"] = g.shift(lag)

    shifted = g.shift(16)
    df["rmean7"] = shifted.groupby(
        [df.store_nbr, df.family], observed=True).transform(
        lambda s: s.rolling(7, min_periods=4).mean())
    df["rmean28"] = shifted.groupby(
        [df.store_nbr, df.family], observed=True).transform(
        lambda s: s.rolling(28, min_periods=14).mean())
    df["samedow4"] = df[["lag21", "lag28", "lag35", "lag42"]].mean(axis=1)
    df["trend"] = df["rmean7"] / df["rmean28"].replace(0, np.nan)

    # calendar
    df["dow"] = df.date.dt.dayofweek
    df["dom"] = df.date.dt.day
    df["month"] = df.date.dt.month
    df["days_to_eom"] = df.date.dt.days_in_month - df.dom
    df["dec_day"] = np.where(df.month == 12, df.dom, 0)

    hol = national_holiday_dates()
    dates = pd.Series(df.date.unique()).sort_values()
    nxt = pd.Series(hol[np.searchsorted(hol, dates.values, side="left").clip(max=len(hol) - 1)])
    prv = pd.Series(hol[(np.searchsorted(hol, dates.values, side="right") - 1).clip(min=0)])
    to_hol = ((nxt.values - dates.values) / np.timedelta64(1, "D")).clip(0, 30)
    since_hol = ((dates.values - prv.values) / np.timedelta64(1, "D")).clip(0, 30)
    cal = pd.DataFrame({"date": dates.values,
                        "days_to_holiday": to_hol,
                        "days_since_holiday": since_hol})
    df = df.merge(cal, on="date", how="left")

    # oil at lag 16
    oil = D.load_oil().rename(columns={"dcoilwtico": "oil"})
    oil["date"] = oil.date + pd.Timedelta(days=16)
    df = df.merge(oil.rename(columns={"oil": "oil_lag16"}), on="date", how="left")

    # quake flags
    df["quake_week"] = df.date.between("2016-04-16", "2016-04-22").astype(int)
    df["quake_month"] = df.date.between("2016-04-16", "2016-05-15").astype(int)
    stores = D.load_stores()[["store_nbr", "state"]].rename(columns={"state": "store_state"})
    df = df.merge(stores, on="store_nbr", how="left")
    df["quake_pichincha"] = (df.quake_month & (df.store_state == "Pichincha")).astype(int)

    df["family"] = df.family.astype("category")
    df["store_state"] = df.store_state.astype("category")
    return df


def main() -> None:
    df = build_features()
    keep = ["date", "store_nbr", "family", "store_state", "active", TARGET] + [
        c for c in NUMERIC if c not in ("dow",)] + ["dow"]
    df[keep].to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"{len(df):,} rows -> features.parquet")
    usable = df[df.active & df.lag42.notna()]
    print(f"trainable rows (active, full lags): {len(usable):,}")


if __name__ == "__main__":
    main()
