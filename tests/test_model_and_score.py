import numpy as np
import pandas as pd

from energyrisk import score
from energyrisk.features import columns, make_features
from energyrisk.model import (
    Forecaster,
    Range,
    baseline,
    fixed_extra,
    linear,
    rolling_extra,
    trees,
    widen_once,
)


def split(table):
    features = make_features(table)
    good = features.notna().all(axis=1) & table["demand"].notna()
    year = table.index.year
    return {y: (features[good & (year == y)], table["demand"][good & (year == y)]) for y in set(year)}


def test_average_error_by_hand():
    result = score.average_error([100, 200], [110, 180])
    assert result["mw"] == 15 and abs(result["percent"] - 10) < 1e-9


def test_cost_by_hand():
    # 10 short at 100 dollars, then 20 over at 25 dollars
    assert score.cost([110, 80], [100, 100]) == 10 * 100 + 20 * 25


def test_inside_range_counts_the_edges():
    assert score.inside_range([1, 2, 3, 4], [1, 1, 1, 1], [3, 3, 3, 3]) == 75


def test_worst_day_is_found():
    hours = pd.date_range("2025-01-01", periods=72, freq="h")
    real = pd.Series(100.0, index=hours)
    guess = real.copy()
    guess.loc["2025-01-02"] = 50
    assert score.worst_days(real, guess, 1).index[0] == pd.Timestamp("2025-01-02")


def test_models_beat_the_baseline_on_fake_data(table):
    parts = split(table)
    names = columns(True)
    simple = score.average_error(parts[2021][1], baseline(parts[2021][0]))["mw"]
    for model in (linear(names), trees(names, max_iter=80)):
        guess = Forecaster(model, names).fit(*parts[2019]).predict(parts[2021][0])
        assert score.average_error(parts[2021][1], guess)["mw"] < simple


def test_learning_the_change_survives_growth(table):
    """Make the last year 2,000 MW higher. Only the second version should keep up."""
    grown = table.copy()
    grown.loc["2021", "demand"] += 2000
    parts = split(grown)
    late = parts[2021][0].index >= "2021-02-01"
    x, real = parts[2021][0][late], parts[2021][1][late]
    errors = {}
    for recent in (True, False):
        names = columns(True, first_version=not recent)
        model = Forecaster(trees(names, max_iter=80), names, recent).fit(*parts[2019])
        errors[recent] = score.average_error(real, model.predict(x))["mw"]
    assert errors[True] < errors[False] / 2


def test_range_is_in_order_and_fixed_widening_hits_the_goal(table):
    parts = split(table)
    raw = Range(columns(True), max_iter=60).fit(*parts[2019]).predict(parts[2020][0])
    guess = widen_once(raw, fixed_extra(raw, parts[2020][1]))
    assert (guess["low"] <= guess["middle"]).all() and (guess["middle"] <= guess["high"]).all()
    assert abs(score.inside_range(parts[2020][1], guess["low"], guess["high"]) - 80) < 1


def test_rolling_widening_only_uses_old_misses(table):
    """Change real demand from one hour on. The range may not react for 48 hours."""
    x, real = split(table)[2021]
    raw = Range(columns(True), max_iter=20).fit(*split(table)[2019]).predict(x)
    changed = real.copy()
    changed.iloc[3000:] += 5000
    before, after = rolling_extra(raw, real), rolling_extra(raw, changed)
    moved = np.flatnonzero((before != after) & before.notna())
    assert moved[0] >= 3000 + 48


def test_same_seed_same_answer(table):
    features, real = split(table)[2019]
    names = columns(False)
    one = trees(names, max_iter=20).fit(features[names], real).predict(features[names][:50])
    two = trees(names, max_iter=20).fit(features[names], real).predict(features[names][:50])
    assert np.array_equal(one, two)
