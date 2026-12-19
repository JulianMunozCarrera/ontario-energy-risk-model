"""Small fake files in the exact shape of the real ones, so tests need no download."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


def write_fake_raw(folder, years):
    rng = np.random.default_rng(0)
    for year in years:
        hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
        angle = 2 * np.pi * (hours.day_of_year.to_numpy() - 20) / 365
        temp = 8 - 15 * np.cos(angle) + 4 * np.sin(2 * np.pi * (hours.hour.to_numpy() - 9) / 24)
        temp = temp + pd.Series(rng.normal(0, 1, len(hours))).rolling(24, min_periods=1).mean() * 8
        temp = temp.to_numpy()
        daily = 2000 * np.sin(2 * np.pi * (hours.hour.to_numpy() - 8) / 24)
        load = 14000 + daily + 130 * np.maximum(14 - temp, 0) + 350 * np.maximum(temp - 18, 0)
        load = load - 1200 * (hours.day_of_week >= 5) + rng.normal(0, 150, len(hours))
        lines = ["\\\\Hourly Demand Report,,,", "\\\\Created at X,,,", f"\\\\For {year},,,"]
        lines.append("Date,Hour,Market Demand,Ontario Demand")
        lines += [f"{t:%Y-%m-%d},{t.hour + 1},{int(v) + 3000},{int(v)}" for t, v in zip(hours, load)]
        (folder / f"demand_{year}.csv").write_text("\n".join(lines) + "\n")
        for city, shift in (("toronto", 0.0), ("ottawa", -2.0)):
            frame = pd.DataFrame(
                {
                    "Climate ID": "1",
                    "Date/Time (LST)": hours.strftime("%Y-%m-%d %H:%M"),
                    "Temp (\u00b0C)": np.round(temp + shift, 1),
                    "Temp Flag": "",
                }
            )
            frame.to_csv(folder / f"weather_{city}_{year}.csv", index=False, encoding="latin-1")


@pytest.fixture(scope="session")
def raw_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    write_fake_raw(folder, range(2019, 2022))
    return folder


@pytest.fixture(scope="session")
def table(raw_folder):
    from energyrisk.load import build_table, load_raw

    return build_table(*load_raw(raw_folder))
