"""Read the raw files and line them up on one clock.

Both sources use Eastern Standard Time all year. They never jump for daylight time.
That is good news: every year has exactly 8,760 hours (8,784 in a leap year).

The catch is the hour labels. The IESO numbers hours 1 to 24, where hour 1 means
midnight to 1 am. The weather files use clock times from 00:00 to 23:00.
Here every row is named by the moment the hour STARTS.
"""

import io
import pathlib

import pandas as pd

CITIES = ("toronto", "ottawa")


def read_demand_file(path):
    """One IESO file. Real data starts under the line that begins with 'Date,'."""
    lines = pathlib.Path(path).read_text(encoding="utf-8-sig").splitlines()
    top = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    raw = pd.read_csv(io.StringIO("\n".join(lines[top:])))
    start = pd.to_datetime(raw["Date"]) + pd.to_timedelta(raw["Hour"].astype(int) - 1, unit="h")
    demand = pd.to_numeric(raw["Ontario Demand"], errors="coerce")
    return pd.DataFrame({"start": start, "demand": demand.astype(float)})


def read_weather_file(path):
    """One Environment Canada file. We only need the time and the temperature."""
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
    time_col = next(c for c in raw.columns if c.startswith("Date/Time"))
    temp_col = next(c for c in raw.columns if c.startswith("Temp ("))
    return pd.DataFrame(
        {
            "start": pd.to_datetime(raw[time_col]),
            "temp": pd.to_numeric(raw[temp_col], errors="coerce"),
        }
    )


def load_raw(folder):
    """Read every file in the folder. Nothing is fixed here, only stacked."""
    folder = pathlib.Path(folder)
    demand_files = sorted(folder.glob("demand_*.csv"))
    if not demand_files:
        raise FileNotFoundError(f"No demand files in {folder}. Run scripts/get_data.py first.")
    demand = pd.concat([read_demand_file(p) for p in demand_files], ignore_index=True)
    weather = {}
    for city in CITIES:
        files = sorted(folder.glob(f"weather_{city}_*.csv"))
        if not files:
            raise FileNotFoundError(f"No weather files for {city} in {folder}.")
        weather[city] = pd.concat([read_weather_file(p) for p in files], ignore_index=True)
    return demand, weather


def check_hours(frame, value):
    """For each year: how many hours should exist, are missing, doubled, or blank."""
    rows = []
    last = frame["start"].max()
    for year, part in frame.groupby(frame["start"].dt.year):
        end = min(pd.Timestamp(year, 12, 31, 23), last)
        expected = pd.date_range(pd.Timestamp(year, 1, 1), end, freq="h")
        rows.append(
            {
                "year": int(year),
                "expected": len(expected),
                "missing": len(expected.difference(pd.DatetimeIndex(part["start"]))),
                "doubled": int(part["start"].duplicated().sum()),
                "blank": int(part[value].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def build_table(demand, weather, max_gap=6):
    """One row per hour: demand and the two temperatures.

    Short weather gaps (up to 6 hours) are filled with a straight line.
    For longer gaps we borrow the other city, moved by the usual difference.
    Demand is never filled in. A missing demand stays missing.
    """
    demand = demand.drop_duplicates("start").set_index("start")["demand"]
    hours = pd.date_range(demand.index.min(), demand.index.max(), freq="h", name="start")
    table = pd.DataFrame({"demand": demand.reindex(hours)})
    for city in CITIES:
        temp = weather[city].drop_duplicates("start").set_index("start")["temp"].reindex(hours)
        table[f"temp_{city}"] = _fill_short_gaps(temp, max_gap)
    usual_gap = (table["temp_toronto"] - table["temp_ottawa"]).median()
    toronto = table["temp_toronto"].fillna(table["temp_ottawa"] + usual_gap)
    ottawa = table["temp_ottawa"].fillna(table["temp_toronto"] - usual_gap)
    table["temp_toronto"], table["temp_ottawa"] = toronto, ottawa
    return table


def _fill_short_gaps(series, max_gap):
    """Fill a gap only if the whole gap is short. Never half fill a long one."""
    blank = series.isna()
    run = (blank != blank.shift()).cumsum()
    run_length = blank.groupby(run).transform("sum")
    filled = series.interpolate(limit_area="inside")
    return series.where(~(blank & (run_length <= max_gap)), filled)
