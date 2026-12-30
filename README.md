# AquaPredict

AI-based water demand forecasting demo built with Streamlit and a Random Forest regressor.

## Current MVP
- Light sky-blue interactive demand dashboard
- Daily historical demand visualisation
- Random Forest model training and evaluation (MAE, RMSE, R²)
- Manual-input daily demand prediction
- CSV upload support

## Important data note
The bundled `data/sample_water_demand.csv` is **synthetic demonstration data** generated for development and testing. It is not measured municipal consumption and must not be presented as real-world evidence. For a research-grade result, replace it with a verified dataset and document its source, geography, time period, units, and limitations.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV schema
Required columns:
- `date` (YYYY-MM-DD)
- `temperature_c`
- `rainfall_mm`
- `population`
- `is_weekend` (0/1)
- `is_holiday` (0/1)
- `water_demand_m3` (target)

## Next development milestones
1. Replace synthetic data with a sourced, documented real dataset.
2. Add time-aware validation and baseline comparisons.
3. Add forecasting for a future horizon, prediction intervals, and model monitoring.
4. Add tests, deployment configuration, and project screenshots.
