# ✈️ Flight Delay Intelligence System

A flight-delay analysis and prediction system: an interactive Streamlit dashboard plus a Random Forest model that predicts arrival delay duration in minutes, with an explanation of the features driving each prediction.

Built on US domestic flight data (BTS-style records, ~9,650 flights after cleaning).

**Live app (public):** https://flight-delay-intelligence-system.streamlit.app — deployed on Streamlit Community Cloud from this repo's `main` branch (entry point `project.py`, which loads `app.py`; Python 3.13). Every push to `main` redeploys it automatically.

## What it does

1. **Loads and cleans** raw flight records (`data_processor.py`) — drops cancelled/incomplete flights, trims the top/bottom 1% of delays, and engineers `dep_hour`, `day_of_week` (Mon=0…Sun=6), `month`, `season` and `delay_category`
2. **Trains a `RandomForestRegressor`** (200 trees, depth 20) inside a scikit-learn `Pipeline` with `StandardScaler` for numeric columns and `OneHotEncoder(handle_unknown="ignore")` for carrier/origin/destination
3. **Evaluates** on a held-out 20% test split: **MAE ≈ 20.6 min, RMSE ≈ 32.1 min, R² ≈ 0.07** (delay duration is inherently noisy — see below)
4. **Ranks feature importance** (departure hour and distance lead)
5. **Serves** everything through a 5-page Streamlit dashboard: overview, deep-dive analysis, prediction form, reports dashboard + feature importance, and an about page

## Project structure

```
app.py                          # Streamlit entry point (streamlit run app.py)
project.py                      # backwards-compatible shim (streamlit run project.py still works)
data_processor.py               # loading, cleaning, feature engineering
model_trainer.py                # preprocessing pipeline, training, metrics, feature importance
visualizer.py                   # Plotly charts and the 3×3 reports dashboard
data/
  flight_data_2024_sample.csv   # sample dataset (10,000 raw flights)
tests/
  test_pipeline.py              # pytest: cleaning, weekday mapping, model, all figures
requirements.txt
requirements-dev.txt            # + pytest
.streamlit/config.toml          # theme
```

## Run it

```bash
git clone https://github.com/Fares7-coder/Flight-Delay-Intelligence-System.git
cd Flight-Delay-Intelligence-System
pip install -r requirements.txt
streamlit run app.py
```

> Requires Python 3.10+. Dependencies are pinned in `requirements.txt` for reproducibility.
> The app resolves the dataset relative to `app.py`, so it works from any working directory and on Streamlit Community Cloud (main file: `app.py`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Metrics (measured on the bundled sample)

| Metric | Value |
|---|---|
| Train/test split | 80/20 (random, seed 42) |
| MAE | ~20.6 minutes |
| RMSE | ~32.1 minutes |
| R² | ~0.07 |

This is a regression task (target = delay length in minutes), so MAE/RMSE/R² are the right measures — accuracy/F1/AUC don't apply. R² is low because most delay drivers (weather, air-traffic, late aircraft) are **not** in this feature set; the model mainly captures carrier/route/hour patterns. Adding departure delay, weather and turnaround features is the natural next step (see below).

## Fixes in the latest revision

- **Reports dashboard crashed** (`ValueError: Trace type 'pie' is not compatible with subplot type 'xy'`) — the pie cell now uses a `domain` subplot spec.
- **Weekday labels were off by one** everywhere: pandas uses Monday=0, but the UI treated 0 as Sunday (charts *and* prediction input). Day names now live in one place (`DAY_NAMES` in `data_processor.py`) and all charts/prediction reuse it.
- **Windows console crash**: emoji `print()` calls in the data loader raised `UnicodeEncodeError` on cp1252/cp1256 consoles and aborted loading. Library code no longer prints; missing file/columns now raise clear errors shown in the UI.
- **Fragile paths**: the CSV was referenced by a hard-coded name with spaces/parentheses relative to the CWD. It now lives at `data/flight_data_2024_sample.csv` and is resolved relative to `app.py`.
- **Deprecated Streamlit API**: `use_container_width=True` replaced with `width="stretch"`; selectbox options are sorted; the external sidebar image (network dependency) was removed; the model now trains via an explicitly cached resource instead of a captured global.
- **Hardening**: required-column validation, numeric/date coercion, guards against empty data, missing days/months in charts (`reindex`), `predict()` before `train()` raises instead of returning `None`, and `save()` works even without a directory component.
- **Reproducibility**: pinned dependencies, proper `.gitignore` (only the bundled sample CSV is tracked), tests, and a Streamlit theme config.

## What I'd improve next

- [ ] Add `dep_delay`, weather and inbound-aircraft features — the biggest expected R² gain
- [ ] Compare XGBoost/LightGBM and HistGradientBoosting against the Random Forest baseline
- [ ] Evaluate a time-based (by-date) split alongside the random split
- [ ] Persist the trained pipeline with `joblib` and load it at startup instead of retraining

## Tech

Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · joblib

---

**Fares Naga** · [LinkedIn](https://www.linkedin.com/in/fares-naga) · [GitHub](https://github.com/Fares7-coder)
