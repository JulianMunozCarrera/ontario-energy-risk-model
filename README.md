# Ontario Energy Risk Model

How much electricity will Ontario need tomorrow, and how wrong could we be?

Most forecasts give you one number. This one gives a low, a middle and a high value for every hour of the next day. Then it checks if that range can be trusted, and what a bad guess would cost.

[![The demo: a forecast for June 23, 2025, with the range, the middle guess and what really happened](docs/screenshot.png)](https://julianmunozcarrera.github.io/ontario-energy-risk-model/)

## In short

- **2.8% off.** That is the average miss on 2025, a year the model was not trained on. "Same as last week" misses by 7.0%. Without knowing the day's temperature, the model misses by 5.1%.
- **78% of hours inside the range.** The goal was 80%. For 2026 so far it is 81%.
- **The first version failed.** Its range held only 70% of the time, because Ontario's demand started climbing and the model was stuck in the past. The fix is the most interesting part of this project.
- **The range still breaks when it matters most.** On June 23, 2025, in a heat wave, 16 of 24 hours landed outside.

## Try it

**[Open the live demo](https://julianmunozcarrera.github.io/ontario-energy-risk-model/)**

Pick a day. Look at the forecast first, then press "Show what happened". The dark days on the calendar are the ones the model got wrong.

(The whole site is `docs/index.html` and one data file. You can also just open it.)

## What the data looks like

![Demand by hour, by weekday, by month, and against temperature](docs/look.png)

- **By hour.** Demand is lowest around 3 am and highest around 6 pm, when people get home and cook.
- **By weekday.** Weekends need about 1 GW less, because many offices and factories are closed.
- **By month.** There are two busy seasons, January and July.
- **Against temperature.** A U shape. Cold days need heating. Hot days need air conditioning, and that side is steeper.

## How it works

1. **Line up the clocks.** The IESO numbers hours 1 to 24. The weather files use 00:00 to 23:00. Both stay on standard time all year, but people do not, so the model gets the hour on the wall clock.
2. **Only use what you would really know.** The forecast is made the day before. So no demand number newer than 48 hours is allowed. The code refuses if you ask for one, and a test proves nothing leaks in from the future.
3. **Learn the change, not the number.** The model predicts how much more or less power we will need than the average of the last 7 days.
4. **Guess three times.** Three tree models learn the low (10%), middle (50%) and high (90%) value.
5. **Keep the range honest.** Every hour, it looks at how far off it was over the last 30 days and makes the range wider or narrower.

```mermaid
flowchart LR
  D[IESO demand] --> T[One clean row per hour]
  W[Toronto and Ottawa temperature] --> T
  T --> F[Features, nothing newer than 48 hours]
  F --> M[Low, middle and high models]
  M --> R[Range]
  P[Misses of the last 30 days] --> R
  R --> C[Does it hold? What does it cost?]
```

## Results

Trained on 2018 to 2023. Settings picked on 2024. Every number below comes from `scripts/run_all.py`.

### How far off is it?

Average miss over the year. Lower is better.

| Model | 2025 | 2025, MW | 2026 so far |
|---|---|---|---|
| Same hour last week | 7.05% | 1197 | 6.58% |
| Linear model, no same day weather | 5.20% | 872 | 4.98% |
| Trees, no same day weather | 5.15% | 878 | 4.77% |
| Linear model, with weather | 3.68% | 606 | 3.66% |
| **Trees, with weather** | **2.76%** | **464** | **2.69%** |

**Read this before you trust the bottom two rows.** "With weather" uses the temperature that really happened. A real forecast only has a predicted temperature, so it would do a bit worse. "No same day weather" uses no temperature newer than 48 hours. Real life sits somewhere between the two.

### Does the range hold?

Real demand should land inside the range 80% of the time.

| Hours inside the range | 2025, with weather | 2025, no same day weather | 2026 so far, with weather |
|---|---|---|---|
| All hours | 78.1% | 78.7% | 81.1% |
| 20 hottest days | 75.4% | 59.4% | 80.8% |
| 20 coldest days | 74.2% | 63.5% | 93.1% |
| Public holidays | 82.4% | 85.2% | 71.4% |

It holds most of the time. It is weaker on extreme days, and much weaker if you do not know the weather.

### What does being wrong cost?

These prices are made up, to show the idea. Say each MWh you are short costs $100, and each MWh you bought and did not need costs $25.

| Plan 2025 with | Cost of being wrong |
|---|---|
| Same hour last week | $666 million |
| Middle guess | $269 million |
| **High value** | **$193 million** |

The most accurate guess is not the cheapest one. When being short hurts more, it pays to aim high on purpose. In my test the high value wins once being short costs about 3 times as much as having extra. Below that, the middle guess wins.

### The 10 worst days

![The week around the hottest day of 2025](docs/range.png)

| Day | Average miss | Guess was | What was going on |
|---|---|---|---|
| Wed, Dec 24 | 1880 MW | too high | Christmas Eve. Not a public holiday, so the model expected a normal Wednesday |
| Mon, Aug 4 | 1650 MW | too high | Civic Holiday. Most people are off, but it is not an official Ontario holiday |
| Mon, Jun 23 | 1495 MW | too low | Heat wave, 35.5 °C |
| Mon, Dec 15 | 1470 MW | too low | Cold morning, -13.5 °C |
| Fri, Dec 19 | 1291 MW | too low | Temperature fell from 8 °C to -4 °C |
| Tue, Dec 16 | 1219 MW | too low | Same cold stretch |
| Sat, Aug 2 | 1150 MW | too high | Civic Holiday weekend |
| Sat, Dec 13 | 1120 MW | too low | Same cold stretch |
| Wed, Dec 10 | 1105 MW | too low | Same cold stretch |
| Sun, Aug 3 | 1099 MW | too high | Civic Holiday weekend |

Two kinds of mistakes: days off that are not on the official list, and fast swings in the weather. The June heat wave set the [highest peak in 12 years](https://ieso.ca/corporate-ieso/media/year-end-data).

## What did not work

My first version learned raw demand. Then I ran it on 2025 and the range held only 70% of the time, and almost every miss was on the same side: too low.

The reason is that Ontario's demand has been climbing. The average hour went from 15.7 GW in 2023 to 16.6 GW in 2025. Trees can only give answers they have seen before, so a model trained on old years keeps guessing old numbers.

Two changes fixed it:

| 2025, with weather | First version | Final version |
|---|---|---|
| Average miss of the middle guess | 4.22% | 2.76% |
| Hours inside the range | 69.8% | 78.1% |
| 20 hottest days inside the range | 37.9% | 75.4% |
| Average width of the range | 1892 MW | 1433 MW |

The new range is narrower and holds more often.

**One thing to be honest about.** I had already seen the 2025 and 2026 scores of the first version when I made the second one. I chose both fixes by testing on 2024 only, with 2025 and 2026 not even loaded. But I knew something was wrong because I had looked. A perfectly clean test would need a new year of data.

## What it cannot do yet

- **It does not use real weather forecasts.** Old forecasts are hard to get. That is the biggest gap between this and a real system.
- **It does not know about days people take off anyway.** Christmas Eve and Civic Holiday are the two worst days. Adding them is the obvious next step. I did not add them after seeing the 2025 results, because that would be cheating on the test.
- **Two cities stand in for the whole province.** Toronto counts for 75% and Ottawa for 25%. I picked those numbers by hand.
- **The prices are made up.** The shape of the result is real, the dollars are not.

## Run it

```bash
git clone https://github.com/JulianMunozCarrera/ontario-energy-risk-model
cd ontario-energy-risk-model
pip install -r requirements.txt
python -m pytest
```

The tests need no data. To get the data (about 30 MB) and redo every number, chart and the demo, in about a minute:

```bash
python scripts/get_data.py
python scripts/run_all.py
```

Every model that gets tried is logged with MLflow. To see them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### On Databricks

1. Make a Git folder from this repo.
2. Upload the files in `data/raw` to the volume `/Volumes/workspace/default/energy_raw`.
3. Run the notebooks in order, or deploy the job in `databricks.yml` and run it with one click.
4. Build the dashboard from the queries in `notebooks/dashboard.sql`.

I ran all four notebooks on Databricks Free Edition, on serverless compute, in December 2026. The model with weather gave the same 2025 scores as on my laptop: a 462 MW average miss (2.76%) and 78.1% of hours inside the range. The model without weather came out a little different, 857 MW instead of 865 MW. Tree models add up many small numbers, and another computer can do that in a slightly different order. Every try is logged in MLflow, and the final model is registered as `workspace.default.ontario_demand`.

Then I deployed the job in `databricks.yml`. One click ran all four notebooks in order on serverless compute, in about 5 minutes. I also made a small Databricks dashboard from `notebooks/dashboard.sql`: the daily range for 2025 next to real demand, and the share of hours inside the range (78.1%).

## Where things are

| File | What it does |
|---|---|
| `energyrisk/load.py` | Reads the raw files, checks for missing hours, lines up the clocks |
| `energyrisk/features.py` | Makes the columns the model learns from |
| `energyrisk/model.py` | The simple rule, the linear model, the trees and the range |
| `energyrisk/score.py` | Average miss, hours inside the range, cost, worst days |
| `energyrisk/pipeline.py` | All the steps in order |
| `notebooks/` | The same steps as Databricks notebooks |
| `docs/` | The demo and the charts |

## Why this project

I worked at Brookfield Renewable as an IT Analyst in End User Services. The work was mostly hands-on, but I was always interested in the engineering, risk, and generation and optimization teams, and I would love to work with them.

Brookfield has about 800 MW of hydro in Ontario. About 490 MW of that is four stations in a row on the Mississagi River. They can store water and release it when demand is high. Water used at 3 am is not there for the 6 pm peak, so a good forecast for tomorrow helps decide when to run. The range matters too, because it shows how much water to keep in case demand comes in higher.

I like using machine learning on real problems like this one, so I built this project with public Ontario data and Databricks.

## How AI tools were used

I planned this project phase by phase, and Claude wrote most of the code from that plan.

## Credits

- Demand: [IESO hourly demand reports](https://reports-public.ieso.ca/public/Demand/)
- Temperature: Environment and Climate Change Canada, stations Toronto Intl A and Ottawa Intl A
- Widening a range by looking at past misses: Romano, Patterson and Candes, "Conformalized Quantile Regression" (2019)

The raw data is not in this repo. `scripts/get_data.py` gets it from the source.
