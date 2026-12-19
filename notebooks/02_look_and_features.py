# Databricks notebook source
# MAGIC %md
# MAGIC # 2. Look at the data, then make the features

# COMMAND ----------

import base64
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

from energyrisk import charts
from energyrisk.load import build_table

spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

demand = spark.table("raw_demand").toPandas().sort_values("start")
every_city = spark.table("raw_weather").toPandas().sort_values("start")
weather = {city: part.drop(columns="city") for city, part in every_city.groupby("city")}
table = build_table(demand, weather)

# COMMAND ----------

# MAGIC %md
# MAGIC Demand is lowest around 13 °C. It rises when it is cold (heating, and lights on for longer) and
# MAGIC rises faster when it is hot (air conditioning).

# COMMAND ----------

charts.look_at_it(table, "/tmp/look.png")
with open("/tmp/look.png", "rb") as picture:
    encoded = base64.b64encode(picture.read()).decode()
displayHTML(f'<img style="max-width:100%" src="data:image/png;base64,{encoded}">')

# COMMAND ----------

# One clean row per hour. The next notebooks read this table.
spark.createDataFrame(table.reset_index()).write.mode("overwrite").saveAsTable("hourly")
