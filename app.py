import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AquaPredict | Water Demand Forecasting", page_icon="💧", layout="wide")
st.markdown("""
<style>
:root {
  --ink: #18324b;
  --muted: #6d8498;
  --sky: #55b8f2;
  --sky-deep: #238fd0;
  --pale: #eaf6ff;
  --line: #d7eaf7;
}
.stApp { background: linear-gradient(180deg, #f7fbff 0%, #edf7ff 100%); color: var(--ink); }
.block-container { padding-top: 2rem; max-width: 1440px; }
h1,h2,h3,h4,p,li,label { color: var(--ink); }
[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #dcecf8; border-radius: 14px;
  padding: 16px; box-shadow: 0 5px 18px rgba(49, 126, 174, .06);
}
[data-testid="stMetricLabel"] { color: #6d8498 !important; }
[data-testid="stMetricValue"] { color: #173b5b !important; }
[data-testid="stSidebar"] { background: #f0f8ff; border-right: 1px solid #dcecf8; }
[data-testid="stFileUploader"], [data-testid="stNumberInput"], [data-testid="stDateInput"],
[data-testid="stSelectbox"] { background: #ffffff; border-radius: 10px; }
.stButton > button {
  background: linear-gradient(90deg, #3aa7e8, #58c5ed); color: #ffffff;
  border: 1px solid #4ab4e9; border-radius: 9px; font-weight: 600;
  padding: .55rem 1.2rem;
}
.stButton > button:hover { border-color: #1689c8; color: #ffffff; }
.hero {
  padding: 27px 31px; border-radius: 18px;
  background: linear-gradient(115deg, #dff2ff 0%, #c8eaff 55%, #b7e5fa 100%);
  border: 1px solid #b8def5; color: #173b5b; margin-bottom: 22px;
  box-shadow: 0 12px 30px rgba(57, 139, 190, .10);
}
.hero h1 { color: #174b70; margin: 0; font-size: 2.35rem; letter-spacing: -.7px; }
.hero p { color: #416d8b; margin: 8px 0 0; font-size: 1.02rem; }
.small-note { color: var(--muted); font-size: .88rem; }
div[data-testid="stPlotlyChart"] {
  background: #ffffff; border: 1px solid #dcecf8; border-radius: 14px;
  padding: 8px; box-shadow: 0 5px 18px rgba(49, 126, 174, .05);
}
.stAlert { border-radius: 12px; }
hr { border-color: #d7eaf7; }
</style>
<div class="hero">
<h1> A Q U A P R E D I C T </h1>
<p>Water demand forecasting · Data insights · Resource planning</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(file):
    return pd.read_csv(file, parse_dates=["date"])

@st.cache_resource
def train_model(data):
    features = ["temperature_c", "rainfall_mm", "population", "is_weekend", "is_holiday", "month", "day_of_year"]
    work = data.copy()
    work["month"] = work["date"].dt.month
    work["day_of_year"] = work["date"].dt.dayofyear
    X, y = work[features], work["water_demand_m3"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=180, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"MAE": mean_absolute_error(y_test, pred),
               "RMSE": mean_squared_error(y_test, pred) ** 0.5,
               "R²": r2_score(y_test, pred)}
    return model, features, metrics

default_path = "data/sample_water_demand.csv"
uploaded = st.sidebar.file_uploader("Upload your own historical CSV", type=["csv"])
try:
    data = load_data(uploaded) if uploaded else load_data(default_path)
except Exception as e:
    st.error(f"Could not read the dataset: {e}")
    st.stop()

required = {"date","temperature_c","rainfall_mm","population","is_weekend","is_holiday","water_demand_m3"}
missing = required - set(data.columns)
if missing:
    st.error("Missing columns: " + ", ".join(sorted(missing)))
    st.stop()

data = data.dropna(subset=list(required)).sort_values("date")
model, features, metrics = train_model(data)
st.caption("Dataset note: the bundled dataset is simulated demonstration data, not measured municipal water consumption. Upload verified local data for real-world use.")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Records", f"{len(data):,}")
c2.metric("Average daily demand", f"{data.water_demand_m3.mean():,.0f} m³")
c3.metric("Model MAE", f"{metrics['MAE']:,.0f} m³")
c4.metric("Model R²", f"{metrics['R²']:.3f}")

left,right = st.columns([1.5,1])
with left:
    st.subheader("Historical water demand")
    st.plotly_chart(px.line(data, x="date", y="water_demand_m3", labels={"date":"Date","water_demand_m3":"Demand (m³)"}, title="Daily demand trend", template="plotly_white",
                         color_discrete_sequence=["#55b8f2"]), use_container_width=True)
with right:
    st.subheader("Demand by month")
    monthly = data.assign(month=data.date.dt.month).groupby("month", as_index=False).water_demand_m3.mean()
    st.plotly_chart(px.bar(monthly, x="month", y="water_demand_m3",
                            labels={"month":"Month","water_demand_m3":"Average demand (m³)"},
                            template="plotly_white", color_discrete_sequence=["#55b8f2"]),
                     use_container_width=True)

st.subheader("Forecast water demand")
st.write("Enter expected conditions to estimate daily demand.")
a,b,c = st.columns(3)
with a:
    forecast_date = st.date_input("Forecast date", value=(data.date.max() + pd.Timedelta(days=1)).date())
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=30.0, step=0.5)
with b:
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=2.0, step=0.5)
    population = st.number_input("Population", min_value=100, value=int(data.population.iloc[-1]), step=1000)
with c:
    is_weekend = st.selectbox("Weekend?", [0,1], format_func=lambda x: "Yes" if x else "No")
    is_holiday = st.selectbox("Holiday?", [0,1], format_func=lambda x: "Yes" if x else "No")

if st.button("Predict water demand", type="primary"):
    row = pd.DataFrame([{"temperature_c":temperature,"rainfall_mm":rainfall,"population":population,
                         "is_weekend":is_weekend,"is_holiday":is_holiday,
                         "month":forecast_date.month,"day_of_year":forecast_date.timetuple().tm_yday}])
    prediction = max(0, float(model.predict(row[features])[0]))
    st.success(f"Estimated daily water demand: **{prediction:,.0f} m³**")
    st.caption("This is a model estimate based on the selected dataset and inputs, not an operational water-supply recommendation.")

with st.expander("Model evaluation and feature importance"):
    st.write({k: round(v, 3) for k,v in metrics.items()})
    importance = pd.DataFrame({"Feature":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=True)
    st.plotly_chart(px.bar(importance,x="Importance",y="Feature",orientation="h",title="Random Forest feature importance", template="plotly_white", color_discrete_sequence=["#55b8f2"]),use_container_width=True)

st.subheader("Data preview")
st.dataframe(data.tail(12), use_container_width=True, hide_index=True)
