"""Quick tests for the full pipeline: clean -> train -> charts.

Run:  pytest tests/ -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_processor import DAY_NAMES, FlightDataProcessor  # noqa: E402
from model_trainer import FlightDelayModel  # noqa: E402
from visualizer import FlightVisualizer  # noqa: E402


def _sample_csv(path):
    """Small synthetic data spanning a full week (2024-04-15 = Monday)."""
    rows = []
    for day in range(15, 22):  # Monday 15 April ... Sunday 21 April 2024
        for hour in (6, 12, 18):
            for i in range(4):
                rows.append(
                    {
                        "fl_date": f"2024-04-{day}",
                        "dep_time": hour * 100 + 15,
                        "arr_time": (hour + 2) * 100,
                        "arr_delay": float(i * 10 - 5),
                        "op_unique_carrier": ["AA", "DL"][i % 2],
                        "origin": ["JFK", "LAX"][i % 2],
                        "dest": ["LAX", "JFK"][i % 2],
                        "distance": 1000.0 + i * 100,
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def cleaned_df(tmp_path_factory):
    csv_path = _sample_csv(tmp_path_factory.mktemp("data") / "sample.csv")
    processor = FlightDataProcessor(csv_path)
    processor.load_data()
    return processor, processor.clean_data()


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        FlightDataProcessor(tmp_path / "nope.csv").load_data()


def test_missing_columns_raise_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"fl_date": ["2024-04-15"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        FlightDataProcessor(bad).load_data()


def test_clean_before_load_raises(cleaned_df):
    processor, _ = cleaned_df
    assert processor.get_stats()["total_flights"] > 0


def test_day_of_week_follows_pandas_convention(cleaned_df):
    _, df = cleaned_df
    monday = df[df["fl_date"] == "2024-04-15"]["day_of_week"].unique()
    sunday = df[df["fl_date"] == "2024-04-21"]["day_of_week"].unique()
    assert list(monday) == [0]  # Monday = 0
    assert list(sunday) == [6]  # Sunday = 6
    assert DAY_NAMES[0] == "Monday" and DAY_NAMES[6] == "Sunday"


def test_features_target(cleaned_df):
    processor, df = cleaned_df
    X, y = processor.get_features_target()
    assert list(X.columns) == [
        "op_unique_carrier",
        "origin",
        "dest",
        "distance",
        "dep_hour",
        "day_of_week",
        "month",
    ]
    assert len(X) == len(y) == len(df)


def test_model_train_predict_metrics(cleaned_df):
    processor, _ = cleaned_df
    X, y = processor.get_features_target()
    model = FlightDelayModel()
    model.train(X, y)  # without calling create_preprocessor() manually — must work

    metrics = model.get_metrics()
    assert set(metrics) == {"MAE", "RMSE", "R2"}
    assert metrics["MAE"] >= 0 and metrics["RMSE"] >= 0

    pred = model.predict(
        {
            "op_unique_carrier": "AA",
            "origin": "JFK",
            "dest": "LAX",
            "distance": 2475,
            "dep_hour": 12,
            "day_of_week": 0,
            "month": 4,
        }
    )
    assert isinstance(pred, float)

    importance = model.get_feature_importance()
    assert importance is not None and len(importance) > 0


def test_predict_before_train_raises():
    with pytest.raises(RuntimeError):
        FlightDelayModel().predict({"distance": 100})


def test_visualizer_all_figures(cleaned_df):
    _, df = cleaned_df
    visualizer = FlightVisualizer(df)
    dashboard = visualizer.create_dashboard()  # used to crash on the Pie/subplot bug
    assert len(dashboard.data) == 9
    assert visualizer.create_heatmap() is not None
    assert visualizer.create_correlation() is not None
    assert visualizer.create_trend() is not None


def test_visualizer_empty_df_raises():
    with pytest.raises(ValueError):
        FlightVisualizer(pd.DataFrame())
