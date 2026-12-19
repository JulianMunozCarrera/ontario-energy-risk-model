# Databricks notebook source
# MAGIC %md
# MAGIC # 4. The risk part
# MAGIC Give a low, middle and high value. Then check if the range can be trusted on 2025.

# COMMAND ----------

# MAGIC %pip install -q -U holidays mlflow scikit-learn

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import ast
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

import mlflow

from energyrisk import pipeline, score
from energyrisk.features import columns

spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

table = spark.table("hourly").toPandas().set_index("start").sort_index()
parts = pipeline.split(table)
trials = spark.table("model_trials").toPandas().query("model == 'trees' and version == 'second'")
best = {}
for weather in (False, True):
    winner = trials[trials["weather"] == weather].sort_values("mw").iloc[0]
    best[weather] = ast.literal_eval(winner["settings"])

guesses, models = pipeline.final_guesses(parts, best)
test = guesses["test"]

# COMMAND ----------

for tag in ("no_weather", "weather"):
    print(tag, score.average_error(test["real"], test[f"middle_{tag}"]))
    print(pipeline.range_report(test, tag))
    print(pipeline.cost_report(test, tag)["total"])
    display(score.worst_days(test["real"], test[f"middle_{tag}"]).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Save the guesses for the dashboard, and the best model in the registry

# COMMAND ----------

keep = ["real", "baseline", "low_weather", "middle_weather", "high_weather", "temp"]
named = test[keep].reset_index(names="start")
spark.createDataFrame(named).write.mode("overwrite").saveAsTable("forecast_2025")

names = columns(True)
example = parts["test"][0][names].head(3).astype(float)
with mlflow.start_run(run_name="final trees"):
    mlflow.log_metrics(
        {f"test_{k}": v for k, v in score.average_error(test["real"], test["trees_weather"]).items()}
    )
    mlflow.sklearn.log_model(
        models["trees_weather"].model,
        name="model",
        input_example=example,
        registered_model_name="workspace.default.ontario_demand",
        # MLflow asks us to name the parts it does not know. We trained this model ourselves.
        skops_trusted_types=[
            "functools.partial",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            "sklearn.utils.validation.check_array",
        ],
    )
