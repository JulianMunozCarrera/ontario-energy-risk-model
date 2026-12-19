"""How wrong are we, can the range be trusted, and what does being wrong cost."""

import numpy as np
import pandas as pd

# Made up prices, in dollars for each megawatt hour. They are here to show the idea.
PRICE_TOO_LOW = 100.0  # we guessed low and have to buy power at the last minute
PRICE_TOO_HIGH = 25.0  # we guessed high and paid for power nobody used


def average_error(real, guess):
    """Average miss in megawatts (MAE) and in percent (MAPE)."""
    real, guess = np.asarray(real, float), np.asarray(guess, float)
    miss = np.abs(real - guess)
    return {"mw": float(miss.mean()), "percent": float((miss / real).mean() * 100)}


def inside_range(real, low, high):
    """Percent of hours where real demand landed inside the range."""
    real = np.asarray(real, float)
    return float(((real >= np.asarray(low)) & (real <= np.asarray(high))).mean() * 100)


def cost(real, guess, too_low=PRICE_TOO_LOW, too_high=PRICE_TOO_HIGH):
    """Total cost of being wrong. Each row is one hour, so MW and MWh match."""
    gap = np.asarray(real, float) - np.asarray(guess, float)
    return float(np.where(gap > 0, gap * too_low, -gap * too_high).sum())


def worst_days(real, guess, n=10):
    """Days with the biggest average miss."""
    frame = pd.DataFrame({"real": real, "guess": guess})
    frame["miss"] = (frame["real"] - frame["guess"]).abs()
    frame["signed"] = frame["real"] - frame["guess"]
    days = frame.groupby(frame.index.normalize()).mean()
    return days.sort_values("miss", ascending=False).head(n)
