"""Run the four notebooks in order with a tiny stand in for Spark.

This proves the Python in them works. It does not prove anything about Databricks itself.
"""

import pathlib
import sys
import types

import pytest

FOLDER = pathlib.Path(__file__).resolve().parent.parent / "notebooks"


class FakeSpark:
    """Keeps tables in a dictionary."""

    def __init__(self):
        self.tables = {}
        self.conf = types.SimpleNamespace(set=lambda key, value: None)

    def table(self, name):
        return types.SimpleNamespace(toPandas=lambda: self.tables[name].copy())

    def createDataFrame(self, frame):
        import pandas as pd

        def write_as(mode):
            def save(name):
                old = [self.tables[name]] if mode == "append" else []
                self.tables[name] = pd.concat([*old, frame], ignore_index=True)

            return types.SimpleNamespace(saveAsTable=save)

        return types.SimpleNamespace(write=types.SimpleNamespace(mode=write_as))


def test_notebooks_run_in_order(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from conftest import write_fake_raw

    from energyrisk import pipeline

    raw = tmp_path / "raw"
    raw.mkdir()
    write_fake_raw(raw, range(2022, 2026))
    monkeypatch.setattr(pipeline, "TREE_TRIALS", [{"max_iter": 20}, {"max_iter": 30}])
    monkeypatch.chdir(FOLDER)
    monkeypatch.setattr(sys, "path", list(sys.path))
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("test", artifact_location=(tmp_path / "files").as_uri())
    mlflow.set_experiment("test")

    spark = FakeSpark()
    widgets = types.SimpleNamespace(text=lambda *a: None, get=lambda name: str(raw))
    tools = {
        "spark": spark,
        "dbutils": types.SimpleNamespace(widgets=widgets),
        "display": lambda thing: None,
        "displayHTML": lambda thing: None,
    }
    for notebook in sorted(FOLDER.glob("0*.py")):
        exec(compile(notebook.read_text(), notebook.name, "exec"), dict(tools))

    saved = {"raw_demand", "raw_weather", "hourly", "model_trials", "forecast_2025"}
    assert saved <= set(spark.tables)
    assert len(spark.tables["forecast_2025"]) == 8760
    assert len(mlflow.search_runs()) >= 5 + 2
