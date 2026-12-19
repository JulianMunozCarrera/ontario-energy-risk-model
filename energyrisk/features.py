"""Turn the hourly table into the columns a model learns from.

The rule for every column: would I really know this when making the forecast?

The forecast for a whole day is made the morning before. At that moment the last
full day we have is two days before the target day. So no demand column may look
back less than 48 hours.
"""

import functools

import holidays
import numpy as np
import pandas as pd

SAFE_LAG = 48  # hours
WEEK = 168  # hours

CALENDAR = ["hour", "weekday", "month", "holiday", "holiday_last_week"]

# First version: raw demand numbers. It failed, see "What did not work" in the README.
FIRST_PAST = ["demand_48h", "demand_week", "demand_recent", "temp_48h"]
FIRST_WEATHER = ["temp", "temp_day", "heating", "cooling"]

# Second version: everything is compared with the last 7 days.
PAST = ["gap_48h", "gap_week", "temp_48h", "temp_recent"]
WEATHER = ["temp", "temp_day", "temp_change", "temp_day_change", "heating_change", "cooling_change"]


@functools.lru_cache
def _ontario_holidays(first, last):
    return frozenset(holidays.country_holidays("CA", subdiv="ON", years=range(first, last + 1)))


def is_holiday(days):
    """True for Ontario public holidays."""
    days = pd.DatetimeIndex(days)
    known = _ontario_holidays(int(days.year.min()), int(days.year.max()))
    return np.array([d in known for d in days.date])


def demand_hours_ago(demand, hours):
    """Demand a set number of hours earlier.

    The index must have every hour, with no holes. If a row were missing, moving
    down by 168 rows would no longer mean one week. So we check.
    """
    if hours < SAFE_LAG:
        raise ValueError(f"{hours} hours ago is not known yet when the forecast is made")
    steps = demand.index.to_series().diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("The table must have one row for every hour")
    return demand.shift(hours)


def make_features(table):
    """Add every feature. Rows keep their order and their index."""
    out = pd.DataFrame(index=table.index)

    # People follow the clock on the wall, which jumps for daylight time.
    # The data does not jump. So we work out the wall clock hour here.
    wall = table.index.tz_localize("Etc/GMT+5").tz_convert("America/Toronto")
    out["hour"] = wall.hour
    out["weekday"] = wall.day_of_week
    out["month"] = wall.month
    day = wall.tz_localize(None).normalize()
    out["holiday"] = is_holiday(day).astype(int)
    out["holiday_last_week"] = is_holiday(day - pd.Timedelta(days=7)).astype(int)

    out["demand_48h"] = demand_hours_ago(table["demand"], SAFE_LAG)
    out["demand_week"] = demand_hours_ago(table["demand"], WEEK)
    # Average of 7 full days, ending 48 hours ago. This is "the current level".
    out["demand_recent"] = _last_week(out["demand_48h"])
    out["gap_48h"] = out["demand_48h"] - out["demand_recent"]
    out["gap_week"] = out["demand_week"] - out["demand_recent"]

    # Most people live near Toronto, so it counts more. 75/25 is a simple choice.
    temp = 0.75 * table["temp_toronto"] + 0.25 * table["temp_ottawa"]
    out["temp_48h"] = temp.shift(SAFE_LAG)
    out["temp_recent"] = _last_week(out["temp_48h"])

    # The rest are only known for sure after the fact. See "same day weather" in the README.
    out["temp"] = temp
    out["temp_day"] = temp.rolling(24, min_periods=20).mean()
    out["heating"] = (16 - temp).clip(lower=0)
    out["cooling"] = (temp - 18).clip(lower=0)
    out["temp_change"] = temp - out["temp_recent"]
    for name in ("temp_day", "heating", "cooling"):
        out[f"{name}_change"] = out[name] - out[name].shift(WEEK)
    return out


def _last_week(known):
    """Average of the last 168 known hours. A few holes are fine."""
    return known.rolling(WEEK, min_periods=WEEK - 12).mean()


def columns(use_weather, first_version=False):
    """Column names, with or without same day weather."""
    past, weather = (FIRST_PAST, FIRST_WEATHER) if first_version else (PAST, WEATHER)
    return CALENDAR + past + (weather if use_weather else [])
