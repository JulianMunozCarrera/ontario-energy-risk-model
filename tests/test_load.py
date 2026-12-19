import numpy as np
import pandas as pd

from energyrisk.load import build_table, check_hours, load_raw, read_demand_file


def test_hour_one_means_midnight(raw_folder):
    demand = read_demand_file(raw_folder / "demand_2019.csv")
    assert demand["start"].iloc[0] == pd.Timestamp("2019-01-01 00:00")
    assert demand["start"].iloc[23] == pd.Timestamp("2019-01-01 23:00")


def test_we_read_ontario_demand_not_market_demand(raw_folder):
    line = (raw_folder / "demand_2019.csv").read_text().splitlines()[4]
    demand = read_demand_file(raw_folder / "demand_2019.csv")
    assert demand["demand"].iloc[0] == float(line.split(",")[3])


def test_check_finds_missing_and_doubled_hours(raw_folder):
    demand, _ = load_raw(raw_folder)
    assert check_hours(demand, "demand")[["missing", "doubled"]].to_numpy().sum() == 0
    broken = pd.concat([demand.drop(index=[5, 6]), demand.iloc[[100]]])
    first = check_hours(broken, "demand").iloc[0]
    assert (first["missing"], first["doubled"]) == (2, 1)


def test_leap_year_has_one_more_day(raw_folder):
    demand, _ = load_raw(raw_folder)
    checked = check_hours(demand, "demand").set_index("year")["expected"]
    assert checked[2020] == 8784 and checked[2021] == 8760


def test_short_weather_gaps_filled_and_long_ones_borrowed(raw_folder):
    demand, weather = load_raw(raw_folder)
    weather = {city: frame.copy() for city, frame in weather.items()}
    weather["toronto"].loc[100:102, "temp"] = np.nan  # short
    weather["toronto"].loc[500:540, "temp"] = np.nan  # long
    table = build_table(demand, weather)
    a, b = weather["toronto"]["temp"][99], weather["toronto"]["temp"][103]
    assert min(a, b) <= table["temp_toronto"].iloc[101] <= max(a, b)
    gap = (table["temp_toronto"] - table["temp_ottawa"]).iloc[500:541]
    assert gap.std() < 1e-9  # a steady offset means it came from Ottawa


def test_missing_demand_is_never_invented(raw_folder):
    demand, weather = load_raw(raw_folder)
    table = build_table(demand.drop(index=[50]), weather)
    assert np.isnan(table["demand"].iloc[50])
