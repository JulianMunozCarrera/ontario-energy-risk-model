"""Charts for the README. One look for all of them."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, PALE, ORANGE = "#257de0", "#b6d5f8", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "text.color": INK,
        "savefig.dpi": 160,
    }
)


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)


def look_at_it(table, path):
    """Four charts: by hour, by weekday, by month, and against temperature."""
    demand = table["demand"] / 1000
    wall = table.index.tz_localize("Etc/GMT+5").tz_convert("America/Toronto")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))

    by_hour = demand.groupby(wall.hour).mean()
    axes[0, 0].plot(by_hour.index, by_hour, color=BLUE, lw=2)
    axes[0, 0].set(xlabel="Hour of the day (clock on the wall)", ylabel="GW", xticks=range(0, 24, 4))
    _title(axes[0, 0], "By hour")

    by_day = demand.groupby(wall.day_of_week).mean()
    axes[0, 1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], by_day, color=BLUE, width=0.6)
    axes[0, 1].set(ylabel="GW")
    _title(axes[0, 1], "By weekday")

    by_month = demand.groupby(wall.month).mean()
    axes[1, 0].bar(range(1, 13), by_month, color=BLUE, width=0.6)
    axes[1, 0].set(ylabel="GW", xticks=range(1, 13), xticklabels=list("JFMAMJJASOND"))
    _title(axes[1, 0], "By month")

    day = table.index.normalize()
    temp = table["temp_toronto"].groupby(day).mean()
    load = demand.groupby(day).mean()
    axes[1, 1].scatter(temp, load, s=7, color=BLUE, alpha=0.3, linewidths=0)
    good = temp.notna() & load.notna()
    curve = np.poly1d(np.polyfit(temp[good], load[good], 4))
    line = np.linspace(temp.quantile(0.005), temp.quantile(0.995), 100)
    axes[1, 1].plot(line, curve(line), color=ORANGE, lw=2)
    axes[1, 1].set(xlabel="Toronto daily average, °C", ylabel="GW")
    _title(axes[1, 1], "Against temperature (one dot is one day)")

    for ax in axes.flat[:3]:
        ax.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def range_chart(out, tag, first, last, path, title):
    """The main picture: the range, the middle guess and what really happened."""
    part = out.loc[first:last]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    low, high = part[f"low_{tag}"] / 1000, part[f"high_{tag}"] / 1000
    ax.fill_between(part.index, low, high, color=PALE, lw=0, label="Range (8 hours in 10)")
    ax.plot(part.index, part[f"middle_{tag}"] / 1000, color=BLUE, lw=2, label="Middle guess")
    ax.plot(part.index, part["real"] / 1000, color=ORANGE, lw=2, label="What really happened")
    ax.set(ylabel="Ontario demand, GW")
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %b %-d"))
    ax.set_xlim(part.index[0], part.index[-1])
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=32)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
