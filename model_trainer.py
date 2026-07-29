# model_trainer.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class FlightDelayModel:
    """نموذج التنبؤ بتأخير الرحلات"""
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metrics = {}
        self.feature_importance = None
        
    def create_preprocessor(self):
        """إنشاء معالج البيانات"""
        categorical = ['op_unique_carrier', 'origin', 'dest']
        numerical = ['distance', 'dep_hour', 'day_of_week', 'month']
        
        self.preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numerical),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)
        ])
        return self.preprocessor
    
    def train(self, X, y):
        """تدريب النموذج"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        pipeline = Pipeline([
            ('preprocessor', self.preprocessor),
            ('model', model)
        ])
        
        pipeline.fit(X_train, y_train)
        self.model = pipeline
        
        y_pred = pipeline.predict(X_test)
        self.metrics = {
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred)
        }
        
        if hasattr(model, 'feature_importances_'):
            self._calculate_feature_importance(model)
        
        return pipeline
    
    def _calculate_feature_importance(self, model):
        cat_features = ['op_unique_carrier', 'origin', 'dest']
        encoder = self.preprocessor.named_transformers_['cat']
        cat_names = encoder.get_feature_names_out(cat_features)
        
        feature_names = ['distance', 'dep_hour', 'day_of_week', 'month'] + list(cat_names)
        
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return self.feature_importance
    
    def predict(self, features):
        if self.model is None:
            return None
        
        if isinstance(features, dict):
            features = pd.DataFrame([features])
        
        return self.model.predict(features)[0]
    
    def save(self, path='models/flight_delay_model.pkl'):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        return path
    
    def load(self, path='models/flight_delay_model.pkl'):
        self.model = joblib.load(path)
        return self.model
    
    def get_metrics(self):
        return self.metrics
    
    def get_feature_importance(self):
        return self.feature_importance