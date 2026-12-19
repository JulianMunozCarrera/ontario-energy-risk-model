"""The guesses: a simple rule, a linear model, trees, and a low/middle/high range."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CALENDAR, SAFE_LAG

SEED = 7
LEVELS = {"low": 0.1, "middle": 0.5, "high": 0.9}
GOAL = 0.8  # the range should hold 8 hours out of 10
MEMORY_DAYS = 30  # how many days of past misses the range remembers


def baseline(features):
    """Tomorrow will look like the same hour one week ago."""
    return features["demand_week"].to_numpy()


def linear(feature_names):
    """A straight line model. Hour, weekday and month become on/off switches."""
    numbers = [c for c in feature_names if c not in CALENDAR]
    prepare = ColumnTransformer(
        [
            ("switches", OneHotEncoder(handle_unknown="ignore"), CALENDAR),
            ("numbers", StandardScaler(), numbers),
        ]
    )
    return make_pipeline(prepare, Ridge(alpha=1.0))


def trees(feature_names, loss="squared_error", level=None, **settings):
    """Many small decision trees, each one fixing the mistakes of the ones before."""
    options = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 40}
    options.update(settings)
    return HistGradientBoostingRegressor(
        loss=loss,
        quantile=level,
        categorical_features=[c == "weekday" for c in feature_names],
        early_stopping=False,
        random_state=SEED,
        **options,
    )


class Forecaster:
    """Wraps a model so it learns the CHANGE from the last 7 days, not the raw demand.

    Trees can only give answers they saw in training. Ontario's demand has climbed
    since 2023, so trees trained on older years guess too low. If the model only has to learn
    "how much more or less than last week", old years stay useful.
    """

    def __init__(self, model, feature_names, from_recent=True):
        self.model = model
        self.feature_names = list(feature_names)
        self.from_recent = from_recent

    def _level(self, features):
        return features["demand_recent"].to_numpy() if self.from_recent else 0.0

    def fit(self, features, real):
        self.model.fit(features[self.feature_names], np.asarray(real) - self._level(features))
        return self

    def predict(self, features):
        return self.model.predict(features[self.feature_names]) + self._level(features)


class Range:
    """Three tree models that give a low, middle and high value."""

    def __init__(self, feature_names, from_recent=True, **settings):
        self.models = {
            name: Forecaster(
                trees(feature_names, loss="quantile", level=level, **settings), feature_names, from_recent
            )
            for name, level in LEVELS.items()
        }

    def fit(self, features, real):
        for model in self.models.values():
            model.fit(features, real)
        return self

    def predict(self, features):
        values = np.column_stack([self.models[name].predict(features) for name in LEVELS])
        values.sort(axis=1)  # makes sure low is never above high
        return pd.DataFrame(values, columns=list(LEVELS), index=features.index)


def outside_by(guess, real):
    """How far real demand fell outside the range. Below zero means it was inside."""
    return np.maximum(guess["low"] - real, real - guess["high"])


def widen_once(guess, extra):
    """Add the same amount on both sides of every hour."""
    out = guess.copy()
    # If the range has to shrink, it may never shrink past the middle.
    out["low"] = np.minimum(guess["low"] - extra, guess["middle"])
    out["high"] = np.maximum(guess["high"] + extra, guess["middle"])
    return out


def fixed_extra(guess, real):
    """First version: learn one number from a whole past year and keep it forever."""
    return float(np.quantile(outside_by(guess, real), GOAL))


def rolling_extra(guess, real, days=MEMORY_DAYS):
    """Second version: look at the misses of the last 30 days, and update every hour.

    If the range has been too narrow lately, it gets wider. It only uses misses that
    are at least 48 hours old, because newer ones are not known at forecast time.
    """
    every_hour = pd.date_range(guess.index[0], guess.index[-1], freq="h")
    missed = outside_by(guess, real).reindex(every_hour).shift(SAFE_LAG)
    extra = missed.rolling(24 * days, min_periods=24 * 10).quantile(GOAL)
    return extra.reindex(guess.index)
