# Baseline, linear model, trees and range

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
GOAL = 0.8  # target share inside the range
MEMORY_DAYS = 30  # days of past errors to use


# Same hour last week
def baseline(features):
    return features["demand_week"].to_numpy()


# Ridge regression with one hot calendar columns
def linear(feature_names):
    numbers = [c for c in feature_names if c not in CALENDAR]
    prepare = ColumnTransformer(
        [
            ("switches", OneHotEncoder(handle_unknown="ignore"), CALENDAR),
            ("numbers", StandardScaler(), numbers),
        ]
    )
    return make_pipeline(prepare, Ridge(alpha=1.0))


# Gradient boosted trees
def trees(feature_names, loss="squared_error", level=None, **settings):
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


# Predicts the change from the last 7 days
class Forecaster:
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


# Low, middle and high models
class Range:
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
        values.sort(axis=1)  # keep low below high
        return pd.DataFrame(values, columns=list(LEVELS), index=features.index)


# Distance outside the range, negative means inside
def outside_by(guess, real):
    return np.maximum(guess["low"] - real, real - guess["high"])


# Widen both sides by the same amount
def widen_once(guess, extra):
    out = guess.copy()
    # Never cross the middle
    out["low"] = np.minimum(guess["low"] - extra, guess["middle"])
    out["high"] = np.maximum(guess["high"] + extra, guess["middle"])
    return out


# Version 1: one fixed widening amount
def fixed_extra(guess, real):
    return float(np.quantile(outside_by(guess, real), GOAL))


# Version 2: widening from the last 30 days
def rolling_extra(guess, real, days=MEMORY_DAYS):
    every_hour = pd.date_range(guess.index[0], guess.index[-1], freq="h")
    missed = outside_by(guess, real).reindex(every_hour).shift(SAFE_LAG)
    extra = missed.rolling(24 * days, min_periods=24 * 10).quantile(GOAL)
    return extra.reindex(guess.index)
