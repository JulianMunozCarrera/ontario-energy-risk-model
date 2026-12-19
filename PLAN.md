# Ontario Energy Risk Model: build plan

You are helping Julian, a third year computer science student, build this in Databricks Free Edition. Read this whole file first. Then do ONLY the phase he asks for, and stop.

## What we are building

A model that predicts tomorrow's electricity demand in Ontario for every hour, and says how unsure it is.

Most student projects give one number. This one gives a low, middle and high value, then checks if that range can be trusted. That is the "risk" part: not just "what will happen" but "how wrong could we be, and what would it cost".

## Rules for you

1. One phase at a time, then stop.
2. Explain each step in 2 or 3 simple sentences before the code.
3. Let Julian write the parts marked [JULIAN WRITES]. Give hints first, then review.
4. Never make up numbers. Every result comes from a notebook in this repo.
5. Use public data only. Nothing from any employer.
6. Python and SQL only. Databricks Free Edition has no R or Scala, and has daily usage limits, so keep jobs small.
7. End each phase with 3 short interview questions.
8. Keep comments short and simple. No em dashes.

## Phase 1: Get the data

1. Download the hourly Ontario demand CSV files from the IESO Data Directory, 2018 to now.
2. Download hourly temperature for Toronto and Ottawa from Environment Canada's historical data.
3. Upload both to Databricks by hand. Free Edition can only reach certain websites, so downloading from inside the notebook may fail.
4. Save them as tables: `raw_demand` and `raw_weather`. Never edit the raw tables.

**Watch out for:** extra header lines in the files, hours numbered 1 to 24, and time zones. Check if each source uses standard time all year or daylight time, and line them up.

**Done when:** a SQL query shows how many hours are missing or doubled for each year.

## Phase 2: Look at it

Make 4 charts: demand by hour, by weekday, by month, and demand against temperature. Write one sentence under each about what it shows.

**Done when:** Julian can explain why demand rises when it is very cold AND very hot.

## Phase 3: A simple guess to beat

Baseline: each hour will be the same as that hour one week ago.

Split by time: train on the oldest years, tune on the next year, test on the newest full year. Never split randomly, because the model would see the future. Do not touch the test year until the end.

**[JULIAN WRITES]** the baseline and the average error.

**Done when:** we have the baseline's average error in megawatts and in percent.

## Phase 4: Train the model

1. Features: hour, weekday, month, Ontario holiday, temperature, demand 48 hours ago, demand one week ago.
2. For each feature ask: "would I really know this when making the forecast the day before?" If not, remove it.
3. Real forecasts use predicted weather. We only have what really happened, so say clearly in the README that this makes our results look a bit better than real life. Also train a version with no same day weather and report both.
4. Start with a linear model, then a gradient boosted tree model.
5. Log every run in MLflow.

**[JULIAN WRITES]** the "demand one week ago" feature, plus a test that proves it never looks ahead.

**Done when:** MLflow shows at least 5 runs next to the baseline.

## Phase 5: The risk part

1. Train the model to predict a low (10%), middle (50%) and high (90%) value.
2. Check it: real demand should land inside the range about 80% of the time. Report the real number, overall and for the hottest and coldest days.
3. Cost: make up a simple, clearly labelled price for guessing too low and too high. Compare the total cost of using the baseline, the middle value and the high value.
4. List the 10 worst days and look up what happened (storm, heat wave, holiday).

**Done when:** Julian can say "the range holds most of the time, but breaks on these days, because...".

## Phase 6: Run it like a real system

1. Make a Databricks job that cleans the data, makes features, trains and scores, in order.
2. Register the best model in MLflow.
3. Build a small dashboard: forecast, range, and real demand.

**Done when:** one click runs everything.

## Phase 7: GitHub

1. Connect the repo with Databricks Git folders, or export the notebooks.
2. README order: one sentence, the best chart, results table (baseline, linear, trees), does the range hold, the worst days, limits, how to run it, how AI tools were used.
3. Do not upload the raw data. Link to where it came from.

## Resume bullet (fill in with REAL numbers only)

> **Ontario Energy Risk Model** | Python, SQL, Databricks, MLflow, scikit-learn
> - Built a day ahead electricity demand forecast on ___ years of public hourly data, cutting error from ___% to ___% against a weekly baseline, with a risk range that held ___% of the time on unseen data.

This goes under Projects. It is not work done for an employer.
