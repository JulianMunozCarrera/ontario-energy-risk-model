"""Run the whole project and save every number the README uses.

    python scripts/run_all.py

Reads data/raw. Writes results/ and docs/.
"""

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from energyrisk import charts, pipeline, score  # noqa: E402
from energyrisk.load import build_table, check_hours, load_raw  # noqa: E402

RESULTS, DOCS = ROOT / "results", ROOT / "docs"
TAGS = ("no_weather", "weather")
RANGES = [prefix + tag for prefix in ("first_", "raw_", "") for tag in TAGS]


def clean(value):
    """Round numbers so the saved file is easy to read."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def test_scores(out):
    names = ["baseline"]
    names += [f"{kind}_{tag}" for kind in ("middle_first", "linear", "trees", "middle") for tag in TAGS]
    return {name: score.average_error(out["real"], out[name]) for name in names}


def describe_worst(out, tag):
    rows = []
    for day, row in score.worst_days(out["real"], out[f"middle_{tag}"]).iterrows():
        hours = out.loc[str(day.date())]
        inside = score.inside_range(hours["real"], hours[f"low_{tag}"], hours[f"high_{tag}"])
        rows.append(
            {
                "day": f"{day:%Y-%m-%d}",
                "weekday": f"{day:%a}",
                "average_miss_mw": row["miss"],
                "real_minus_guess_mw": row["signed"],
                "hours_inside_range_percent": inside,
                "temp_low": float(hours["temp"].min()),
                "temp_high": float(hours["temp"].max()),
                "holiday": bool(hours["holiday"].max()),
            }
        )
    return rows


def site_data(out):
    """The unseen year in a small file for the web page."""
    hours = out.reindex(pd.date_range(out.index[0], out.index[-1], freq="h"))
    keep = {"real": "real", "base": "baseline", "low": "low_weather", "mid": "middle_weather",
            "high": "high_weather"}  # fmt: skip

    def whole(series):
        return [None if pd.isna(v) else int(round(v)) for v in series]

    data = {short: whole(hours[name]) for short, name in keep.items()}
    data["temp"] = [None if pd.isna(v) else round(float(v), 1) for v in hours["temp"]]
    data["start"] = f"{hours.index[0]:%Y-%m-%dT%H:%M}"
    return data


def main():
    began = time.time()
    RESULTS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)

    demand, weather = load_raw(ROOT / "data" / "raw")
    checks = {"demand": check_hours(demand, "demand").to_dict("records")}
    for city, frame in weather.items():
        checks[f"weather_{city}"] = check_hours(frame, "temp").to_dict("records")
    table = build_table(demand, weather)
    charts.look_at_it(table, DOCS / "look.png")
    parts = pipeline.split(table)

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("ontario-demand")

    def log(name, settings, scores):
        with mlflow.start_run(run_name=name):
            mlflow.log_params(settings)
            mlflow.log_metrics({f"tune_{name}": value for name, value in scores.items()})

    tuning, best = pipeline.tune(parts, log)
    guesses, _ = pipeline.final_guesses(parts, best)
    test = guesses["test"]

    results = {
        "hours": {k: len(v[0]) for k, v in parts.items()},
        "first_hour": str(table.index[0]),
        "last_hour": str(table.index[-1]),
        "data_checks": checks,
        "average_demand_by_year": table["demand"].groupby(table.index.year).mean().to_dict(),
        "tuning": tuning,
        "best_tree_settings": {tag: best[tag == "weather"] for tag in TAGS},
        "test_scores": test_scores(test),
        "range": {name: pipeline.range_report(test, name) for name in RANGES},
        "cost": {tag: pipeline.cost_report(test, tag) for tag in TAGS},
        "worst_days": {tag: describe_worst(test, tag) for tag in TAGS},
    }
    if "extra" in guesses:
        extra = guesses["extra"]
        results["extra_scores"] = test_scores(extra)
        results["extra_range"] = {name: pipeline.range_report(extra, name) for name in RANGES}

    (RESULTS / "results.json").write_text(json.dumps(clean(results), indent=2) + "\n")
    (DOCS / "data.js").write_text("window.DATA = " + json.dumps(site_data(test), separators=(",", ":")))

    hot = test["temp"].groupby(test.index.normalize()).mean().idxmax()
    first = hot - pd.Timedelta(days=3)
    charts.range_chart(
        test, "weather", first, first + pd.Timedelta(days=6, hours=23), DOCS / "range.png",
        f"The week around the hottest day of {pipeline.TEST_YEAR}",
    )  # fmt: skip

    for name, scores in results["test_scores"].items():
        print(f"{name:22} {scores['mw']:7.0f} MW  {scores['percent']:5.2f}%")
    for name in RANGES:
        print(f"{name:18} inside the range {results['range'][name]['overall']:.1f}% of the time")
    print(f"Finished in {time.time() - began:.0f} seconds")


if __name__ == "__main__":
    main()
