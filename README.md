# ✈️ Flight Delay Intelligence System

A regression pipeline that predicts **how long a flight will be delayed**, plus a Streamlit dashboard for exploring the predictions and the features driving them.

Built on US domestic flight data. This is the project I use to practise the full lifecycle: cleaning, feature engineering, model training, evaluation and deployment — not just a notebook.

## What it does

1. **Loads and cleans** raw flight records (`data_processor.py`)
2. **Engineers features** from carrier, route, distance, hour of day, weekday and month
3. **Trains a `RandomForestRegressor`** (200 trees, depth 20) inside a scikit-learn `Pipeline`, with `StandardScaler` for numeric columns and `OneHotEncoder` for carrier, origin and destination
4. **Evaluates** with MAE, RMSE and R² on a held-out 20% test split
5. **Ranks feature importance** so you can see *why* the model predicts a delay
6. **Serves** predictions and charts through Streamlit

## Project structure

```
├── project.py          # entry point / Streamlit app
├── data_processor.py   # loading, cleaning, feature engineering
├── model_trainer.py    # preprocessing pipeline, training, metrics, feature importance
├── visualizer.py       # charts and dashboards
├── requirements.txt
└── flight_data_2024_sample (2).csv
```

## Run it

```bash
git clone https://github.com/Fares7-coder/Flight-Delay-Intelligence-System.git
cd Flight-Delay-Intelligence-System
pip install -r requirements.txt
streamlit run project.py
```

## Metrics

The model reports **MAE**, **RMSE** and **R²** on the test split. Run `model_trainer.py` to reproduce them on your machine.

> This is a regression task — the target is delay length in minutes, so MAE/RMSE/R² are the right measures. Accuracy, F1 and ROC-AUC don't apply here.

## What I'd improve next

- [ ] Rename `flight_data_2024_sample (2).csv` to `flight_data_2024_sample.csv`, then move the dataset out of the repo and download it via a `data/README` link or `kagglehub`
- [ ] Compare XGBoost and LightGBM against the Random Forest baseline
- [ ] Add a proper train/test time split (by date) instead of a random split, to avoid leakage
- [ ] Wrap preprocessing in `ColumnTransformer` saved alongside the model with `joblib`
- [ ] Add tests for the cleaning functions

## Tech

Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · joblib

---

**Fares Naga** — [LinkedIn](https://www.linkedin.com/in/fares-naga) · [GitHub](https://github.com/Fares7-coder)
