"""The whole project in order. Used by scripts/run_all.py and by the notebooks."""

import numpy as np
import pandas as pd

from . import score
from .features import columns, make_features
from .model import Forecaster, Range, baseline, fixed_extra, linear, rolling_extra, trees, widen_once

TUNE_YEAR = 2024  # used to pick settings
TEST_YEAR = 2025  # the main exam
EXTRA_YEAR = 2026  # the year so far, as a second look at unseen data

# Settings tried on the tuning year. Small on purpose.
TREE_TRIALS = [
    {"max_iter": 300, "max_leaf_nodes": 31},
    {"max_iter": 600, "max_leaf_nodes": 31},
    {"max_iter": 600, "max_leaf_nodes": 63},
    {"max_iter": 1000, "max_leaf_nodes": 31, "learning_rate": 0.03},
]


def split(table):
    """Cut by time, never at random. A random cut would let the model see the future."""
    features = make_features(table)
    ready = features.notna().all(axis=1) & table["demand"].notna()
    features, real = features[ready], table["demand"][ready]
    year = features.index.year
    return {
        "train": (features[year < TUNE_YEAR], real[year < TUNE_YEAR]),
        "tune": (features[year == TUNE_YEAR], real[year == TUNE_YEAR]),
        "test": (features[year == TEST_YEAR], real[year == TEST_YEAR]),
        "extra": (features[year == EXTRA_YEAR], real[year == EXTRA_YEAR]),
    }


def tune(parts, log=None):
    """Try each model on the tuning year. Returns all scores and the best tree settings."""
    log = log or (lambda name, settings, scores: None)
    (x_train, y_train), (x_tune, y_tune) = parts["train"], parts["tune"]
    rows = []

    def add(name, version, weather, settings, guess):
        scores = score.average_error(y_tune, guess)
        scores["bias_mw"] = float((y_tune - guess).mean())
        log(f"{name} {version}", {"same_day_weather": weather, **settings}, scores)
        rows.append({"model": name, "version": version, "weather": weather, "settings": settings, **scores})

    add("baseline", "", False, {}, baseline(x_tune))
    best = {}
    for weather in (False, True):
        for version in ("first", "second"):
            names = columns(weather, version == "first")
            recent = version == "second"
            fitted = Forecaster(linear(names), names, recent).fit(x_train, y_train)
            add("linear", version, weather, {}, fitted.predict(x_tune))
            for settings in TREE_TRIALS if recent else TREE_TRIALS[:1]:
                fitted = Forecaster(trees(names, **settings), names, recent).fit(x_train, y_train)
                add("trees", version, weather, settings, fitted.predict(x_tune))
        tried = [r for r in rows if (r["model"], r["version"], r["weather"]) == ("trees", "second", weather)]
        best[weather] = min(tried, key=lambda r: r["mw"])["settings"]
    return rows, best


def final_guesses(parts, best):
    """Train once on the training years, then guess every hour after them."""
    x_train, y_train = parts["train"]
    x_new = pd.concat([parts[p][0] for p in ("tune", "test", "extra")])
    real = pd.concat([parts[p][1] for p in ("tune", "test", "extra")])
    is_tune = x_new.index.year == TUNE_YEAR
    out = pd.DataFrame({"real": real, "baseline": baseline(x_new)}, index=x_new.index)
    models = {}

    for weather in (False, True):
        tag = "weather" if weather else "no_weather"
        names = columns(weather)
        models[f"linear_{tag}"] = Forecaster(linear(names), names).fit(x_train, y_train)
        models[f"trees_{tag}"] = Forecaster(trees(names, **best[weather]), names).fit(x_train, y_train)
        for kind in ("linear", "trees"):
            out[f"{kind}_{tag}"] = models[f"{kind}_{tag}"].predict(x_new)

        models[f"range_{tag}"] = Range(names, **best[weather]).fit(x_train, y_train)
        raw = models[f"range_{tag}"].predict(x_new)
        _keep(out, widen_once(raw, rolling_extra(raw, real)), tag)
        _keep(out, raw, f"raw_{tag}")

        # The version that failed. It stays here so the README can show why.
        old_names = columns(weather, first_version=True)
        old = Range(old_names, from_recent=False, **TREE_TRIALS[0]).fit(x_train, y_train).predict(x_new)
        _keep(out, widen_once(old, fixed_extra(old[is_tune], real[is_tune])), f"first_{tag}")

    out["temp"], out["holiday"] = x_new["temp"], x_new["holiday"]
    year = out.index.year
    return {"test": out[year == TEST_YEAR], "extra": out[year == EXTRA_YEAR]}, models


def _keep(out, guess, tag):
    for side in ("low", "middle", "high"):
        out[f"{side}_{tag}"] = guess[side]


def extreme_days(temp, n=20):
    """The n hottest and n coldest days, by daily average temperature."""
    daily = temp.groupby(temp.index.normalize()).mean().sort_values()
    return daily.index[-n:], daily.index[:n]


def range_report(out, tag):
    """How often real demand landed inside the range: overall, and on hard days."""
    low, high = out[f"low_{tag}"], out[f"high_{tag}"]
    hot, cold = extreme_days(out["temp"])
    day = out.index.normalize()

    def inside(rows):
        return score.inside_range(out["real"][rows], low[rows], high[rows])

    return {
        "overall": inside(np.ones(len(out), bool)),
        "hottest_20_days": inside(day.isin(hot)),
        "coldest_20_days": inside(day.isin(cold)),
        "holidays": inside(out["holiday"].to_numpy() == 1),
        "above_range": float((out["real"] > high).mean() * 100),
        "below_range": float((out["real"] < low).mean() * 100),
        "average_width_mw": float((high - low).mean()),
    }


def cost_report(out, tag):
    """Total cost of each choice, and how it depends on the made up prices."""
    choices = {"baseline": out["baseline"], "middle": out[f"middle_{tag}"], "high": out[f"high_{tag}"]}
    totals = {name: score.cost(out["real"], guess) for name, guess in choices.items()}
    by_ratio = []
    for ratio in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20):
        row = {
            name: score.cost(out["real"], guess, too_low=25.0 * ratio, too_high=25.0)
            for name, guess in choices.items()
        }
        by_ratio.append({"ratio": ratio, **row, "cheapest": min(row, key=row.get)})
    return {"total": totals, "by_ratio": by_ratio}
