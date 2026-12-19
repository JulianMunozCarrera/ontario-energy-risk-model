# Databricks notebook source
# MAGIC %md
# MAGIC # 3. A simple guess to beat, then the models
# MAGIC Train on 2018 to 2023. Pick settings on 2024. Do not look at 2025 yet.

# COMMAND ----------

# MAGIC %pip install -q holidays

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

import mlflow
import pandas as pd

from energyrisk import pipeline

spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

table = spark.table("hourly").toPandas().set_index("start").sort_index()
parts = pipeline.split(table)
print({name: len(rows) for name, (rows, _) in parts.items()})

# COMMAND ----------


def log(name, settings, scores):
    """One MLflow run for each thing we try."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params(settings)
        mlflow.log_metrics({f"tune_{key}": value for key, value in scores.items()})


rows, best = pipeline.tune(parts, log)
tried = pd.DataFrame(rows).assign(settings=lambda t: t["settings"].astype(str))
display(tried.sort_values("mw"))

# COMMAND ----------

spark.createDataFrame(tried).write.mode("overwrite").saveAsTable("model_trials")
