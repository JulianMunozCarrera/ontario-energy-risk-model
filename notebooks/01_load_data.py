# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Load the data
# MAGIC Upload everything from `data/raw` to the volume below first. Free Edition can only reach
# MAGIC certain websites, so the download happens on your own computer (`scripts/get_data.py`).
# MAGIC
# MAGIC The raw tables are never edited after this notebook.

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

from energyrisk.load import check_hours, load_raw

dbutils.widgets.text("folder", "/Volumes/workspace/default/energy_raw")
folder = dbutils.widgets.get("folder")

# No daylight time here. UTC never jumps, so Spark will not move or drop an hour.
spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

demand, weather = load_raw(folder)
both_cities = [frame.assign(city=city) for city, frame in weather.items()]

spark.createDataFrame(demand).write.mode("overwrite").saveAsTable("raw_demand")
for number, frame in enumerate(both_cities):
    mode = "overwrite" if number == 0 else "append"
    spark.createDataFrame(frame).write.mode(mode).saveAsTable("raw_weather")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Are any hours missing or doubled?
# MAGIC A normal year has 8,760 hours. A leap year has 8,784. The current year is still filling up.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT year(start) AS year,
# MAGIC        count(*) AS rows,
# MAGIC        count(DISTINCT start) AS different_hours,
# MAGIC        count(*) - count(DISTINCT start) AS doubled,
# MAGIC        CAST((unix_timestamp(max(start)) - unix_timestamp(min(start))) / 3600 + 1 AS INT)
# MAGIC          - count(DISTINCT start) AS missing
# MAGIC FROM raw_demand
# MAGIC GROUP BY year(start)
# MAGIC ORDER BY year

# COMMAND ----------

# The same check in Python, which also counts blank values
display(check_hours(demand, "demand"))
for city, frame in weather.items():
    print(city)
    display(check_hours(frame, "temp"))
