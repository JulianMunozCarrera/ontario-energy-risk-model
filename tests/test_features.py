import numpy as np
import pandas as pd
import pytest

from energyrisk.features import FIRST_PAST, PAST, columns, demand_hours_ago, is_holiday, make_features


def test_one_week_ago_is_one_week_ago(table):
    features = make_features(table)
    row = 5000
    when = table.index[row] - pd.Timedelta(days=7)
    assert features["demand_week"].iloc[row] == table["demand"].loc[when]


def test_past_columns_never_look_ahead(table):
    """Change everything from a moment on. Nothing the model uses may move too early."""
    row = 6000
    changed = table.copy()
    changed.iloc[row:] = 999_999.0
    names = sorted({*PAST, *FIRST_PAST})
    before = make_features(table)[names]
    after = make_features(changed)[names]
    moved = (before != after) & ~(before.isna() & after.isna())
    first_moved = np.flatnonzero(moved.any(axis=1))[0]
    assert first_moved == row + 48


def test_asking_for_yesterday_is_refused(table):
    with pytest.raises(ValueError, match="not known yet"):
        demand_hours_ago(table["demand"], 24)


def test_a_hole_in_the_hours_is_refused(table):
    with pytest.raises(ValueError, match="every hour"):
        demand_hours_ago(table["demand"].drop(table.index[10]), 168)


def test_wall_clock_hour_jumps_in_summer(table):
    hours = make_features(table)["hour"]
    assert hours.loc["2021-01-15 12:00"] == 12
    assert hours.loc["2021-07-15 12:00"] == 13


def test_ontario_holidays():
    days = pd.to_datetime(["2025-07-01", "2025-02-17", "2025-12-25", "2025-07-02"])
    assert is_holiday(days).tolist() == [True, True, True, False]


def test_no_weather_version_has_no_same_day_weather():
    for first in (True, False):
        extra = set(columns(True, first)) - set(columns(False, first))
        assert "temp" in extra and not extra & {*PAST, *FIRST_PAST}
