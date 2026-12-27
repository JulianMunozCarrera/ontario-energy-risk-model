# Build the model features

import functools

import holidays
import numpy as np
import pandas as pd

SAFE_LAG = 48  # hours
WEEK = 168  # hours

CALENDAR = ["hour", "weekday", "month", "holiday", "holiday_last_week"]

# Version 1: raw demand
FIRST_PAST = ["demand_48h", "demand_week", "demand_recent", "temp_48h"]
FIRST_WEATHER = ["temp", "temp_day", "heating", "cooling"]

# Version 2: compared with the last 7 days
PAST = ["gap_48h", "gap_week", "temp_48h", "temp_recent"]
WEATHER = ["temp", "temp_day", "temp_change", "temp_day_change", "heating_change", "cooling_change"]


@functools.lru_cache
def _ontario_holidays(first, last):
    return frozenset(holidays.country_holidays("CA", subdiv="ON", years=range(first, last + 1)))


# True on Ontario public holidays
def is_holiday(days):
    days = pd.DatetimeIndex(days)
    known = _ontario_holidays(int(days.year.min()), int(days.year.max()))
    return np.array([d in known for d in days.date])


# Past demand, at least 48 hours old
def demand_hours_ago(demand, hours):
    if hours < SAFE_LAG:
        raise ValueError(f"{hours} hours ago is not known yet when the forecast is made")
    steps = demand.index.to_series().diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("The table must have one row for every hour")
    return demand.shift(hours)


# Add all features
def make_features(table):
    out = pd.DataFrame(index=table.index)

    # Convert to local time
    wall = table.index.tz_localize("Etc/GMT+5").tz_convert("America/Toronto")
    out["hour"] = wall.hour
    out["weekday"] = wall.day_of_week
    out["month"] = wall.month
    day = wall.tz_localize(None).normalize()
    out["holiday"] = is_holiday(day).astype(int)
    out["holiday_last_week"] = is_holiday(day - pd.Timedelta(days=7)).astype(int)

    out["demand_48h"] = demand_hours_ago(table["demand"], SAFE_LAG)
    out["demand_week"] = demand_hours_ago(table["demand"], WEEK)
    # 7 day average, ending 48 hours ago
    out["demand_recent"] = _last_week(out["demand_48h"])
    out["gap_48h"] = out["demand_48h"] - out["demand_recent"]
    out["gap_week"] = out["demand_week"] - out["demand_recent"]

    # Weighted temperature, 75% Toronto
    temp = 0.75 * table["temp_toronto"] + 0.25 * table["temp_ottawa"]
    out["temp_48h"] = temp.shift(SAFE_LAG)
    out["temp_recent"] = _last_week(out["temp_48h"])

    # Same day weather
    out["temp"] = temp
    out["temp_day"] = temp.rolling(24, min_periods=20).mean()
    out["heating"] = (16 - temp).clip(lower=0)
    out["cooling"] = (temp - 18).clip(lower=0)
    out["temp_change"] = temp - out["temp_recent"]
    for name in ("temp_day", "heating", "cooling"):
        out[f"{name}_change"] = out[name] - out[name].shift(WEEK)
    return out


# 7 day average, allows 12 missing hours
def _last_week(known):
    return known.rolling(WEEK, min_periods=WEEK - 12).mean()


# Feature names, with or without weather
def columns(use_weather, first_version=False):
    past, weather = (FIRST_PAST, FIRST_WEATHER) if first_version else (PAST, WEATHER)
    return CALENDAR + past + (weather if use_weather else [])
