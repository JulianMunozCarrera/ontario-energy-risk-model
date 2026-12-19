"""Every result in the README must match results.json, so the two can not drift apart."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = json.loads((ROOT / "results" / "results.json").read_text())


def test_error_table():
    rows = {
        "Same hour last week": "baseline",
        "Linear model, no same day weather": "linear_no_weather",
        "Trees, no same day weather": "trees_no_weather",
        "Linear model, with weather": "linear_weather",
        "Trees, with weather": "trees_weather",
    }
    plain = README.replace("**", "")
    for label, name in rows.items():
        now, later = RESULTS["test_scores"][name], RESULTS["extra_scores"][name]
        row = f"| {label} | {now['percent']:.2f}% | {now['mw']:.0f} | {later['percent']:.2f}% |"
        assert row in plain, row


def test_range_table():
    rows = {
        "All hours": "overall",
        "20 hottest days": "hottest_20_days",
        "20 coldest days": "coldest_20_days",
        "Public holidays": "holidays",
    }
    for label, name in rows.items():
        values = [
            RESULTS["range"]["weather"][name],
            RESULTS["range"]["no_weather"][name],
            RESULTS["extra_range"]["weather"][name],
        ]
        row = f"| {label} | " + " | ".join(f"{v:.1f}%" for v in values) + " |"
        assert row in README, row


def test_first_and_final_version():
    first, final = RESULTS["range"]["first_weather"], RESULTS["range"]["weather"]
    scores = RESULTS["test_scores"]
    for row in (
        f"| {scores['middle_first_weather']['percent']:.2f}% | {scores['middle_weather']['percent']:.2f}% |",
        f"| {first['overall']:.1f}% | {final['overall']:.1f}% |",
        f"| {first['hottest_20_days']:.1f}% | {final['hottest_20_days']:.1f}% |",
        f"| {first['average_width_mw']:.0f} MW | {final['average_width_mw']:.0f} MW |",
    ):
        assert row in README, row


def test_costs_and_worst_days():
    plain = README.replace("**", "")
    total = RESULTS["cost"]["weather"]["total"]
    for label, name in {
        "Same hour last week": "baseline",
        "Middle guess": "middle",
        "High value": "high",
    }.items():
        assert f"| {label} | ${total[name] / 1e6:.0f} million |" in plain
    for day in RESULTS["worst_days"]["weather"]:
        side = "too low" if day["real_minus_guess_mw"] > 0 else "too high"
        assert f"| {day['average_miss_mw']:.0f} MW | {side} |" in README, day["day"]
