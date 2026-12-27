# Load and clean the raw data (EST all year)

import io
import pathlib

import pandas as pd

CITIES = ("toronto", "ottawa")


# Read one IESO file, skip the header lines
def read_demand_file(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8-sig").splitlines()
    top = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    raw = pd.read_csv(io.StringIO("\n".join(lines[top:])))
    start = pd.to_datetime(raw["Date"]) + pd.to_timedelta(raw["Hour"].astype(int) - 1, unit="h")
    demand = pd.to_numeric(raw["Ontario Demand"], errors="coerce")
    return pd.DataFrame({"start": start, "demand": demand.astype(float)})


# Read time and temperature from one weather file
def read_weather_file(path):
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
    time_col = next(c for c in raw.columns if c.startswith("Date/Time"))
    temp_col = next(c for c in raw.columns if c.startswith("Temp ("))
    return pd.DataFrame(
        {
            "start": pd.to_datetime(raw[time_col]),
            "temp": pd.to_numeric(raw[temp_col], errors="coerce"),
        }
    )


# Read all raw files
def load_raw(folder):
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


# Count missing, doubled and blank hours per year
def check_hours(frame, value):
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


# One row per hour with demand and temperatures
def build_table(demand, weather, max_gap=6):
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


# Fill short gaps only
def _fill_short_gaps(series, max_gap):
    blank = series.isna()
    run = (blank != blank.shift()).cumsum()
    run_length = blank.groupby(run).transform("sum")
    filled = series.interpolate(limit_area="inside")
    return series.where(~(blank & (run_length <= max_gap)), filled)
