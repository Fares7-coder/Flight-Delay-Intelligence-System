# model_trainer.py
"""Flight delay duration prediction model (Random Forest Regression)."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["op_unique_carrier", "origin", "dest"]
NUMERICAL_FEATURES = ["distance", "dep_hour", "day_of_week", "month"]


class FlightDelayModel:
    """Flight delay prediction model."""

    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metrics = {}
        self.feature_importance = None

    def create_preprocessor(self):
        """Build the preprocessor (scale numerics + one-hot encode categoricals)."""
        self.preprocessor = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERICAL_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ]
        )
        return self.preprocessor

    def train(self, X, y):
        """Train on 80% and evaluate on a held-out 20%."""
        if self.preprocessor is None:
            self.create_preprocessor()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        regressor = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )
        pipeline = Pipeline(
            [("preprocessor", self.preprocessor), ("model", regressor)]
        )
        pipeline.fit(X_train, y_train)
        self.model = pipeline

        y_pred = pipeline.predict(X_test)
        self.metrics = {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": float(r2_score(y_test, y_pred)),
        }

        if hasattr(regressor, "feature_importances_"):
            self._calculate_feature_importance(regressor)
        return pipeline

    def _calculate_feature_importance(self, model):
        encoder = self.preprocessor.named_transformers_["cat"]
        cat_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        feature_names = NUMERICAL_FEATURES + list(cat_names)

        self.feature_importance = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        return self.feature_importance

    def predict(self, features):
        """Predict from a single dict or a DataFrame (one float per row)."""
        if self.model is None:
            raise RuntimeError("Model not trained yet — call train() first")
        if isinstance(features, dict):
            features = pd.DataFrame([features])
        predictions = self.model.predict(features)
        if isinstance(features, pd.DataFrame) and len(features) == 1:
            return float(predictions[0])
        return predictions

    def save(self, path="models/flight_delay_model.pkl"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        return str(path)

    def load(self, path="models/flight_delay_model.pkl"):
        self.model = joblib.load(path)
        return self.model

    def get_metrics(self):
        return dict(self.metrics)

    def get_feature_importance(self):
        return self.feature_importance
