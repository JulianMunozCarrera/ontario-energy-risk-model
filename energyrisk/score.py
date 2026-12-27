# Error, range and cost scores

import numpy as np
import pandas as pd

# Made up prices, $ per MWh
PRICE_TOO_LOW = 100.0  # short on power
PRICE_TOO_HIGH = 25.0  # extra power


# MAE and MAPE
def average_error(real, guess):
    real, guess = np.asarray(real, float), np.asarray(guess, float)
    miss = np.abs(real - guess)
    return {"mw": float(miss.mean()), "percent": float((miss / real).mean() * 100)}


# Percent of hours inside the range
def inside_range(real, low, high):
    real = np.asarray(real, float)
    return float(((real >= np.asarray(low)) & (real <= np.asarray(high))).mean() * 100)


# Total cost of the errors
def cost(real, guess, too_low=PRICE_TOO_LOW, too_high=PRICE_TOO_HIGH):
    gap = np.asarray(real, float) - np.asarray(guess, float)
    return float(np.where(gap > 0, gap * too_low, -gap * too_high).sum())


# Days with the biggest error
def worst_days(real, guess, n=10):
    frame = pd.DataFrame({"real": real, "guess": guess})
    frame["miss"] = (frame["real"] - frame["guess"]).abs()
    frame["signed"] = frame["real"] - frame["guess"]
    days = frame.groupby(frame.index.normalize()).mean()
    return days.sort_values("miss", ascending=False).head(n)
