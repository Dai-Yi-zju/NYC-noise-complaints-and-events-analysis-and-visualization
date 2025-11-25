import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from datetime import datetime
import altair as alt
from statsmodels.sandbox.regression.predstd import wls_prediction_std

st.title("NYC Noise Complaint Predictor")
st.markdown("""
This tool predicts NYC daily noise complaints using a linear regression model that captures:

- **Seasonality** (month sine/cosine)
- **Year trend**
- **Weekday effects**

All features are automatically aligned to the trained model to ensure stable predictions.
""")

# ================================
# Load Data
# ================================
df = pd.read_parquet("data/daily_event_noise.parquet")

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.weekday

# Seasonal features
df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
df["month_cos"] = np.cos(2*np.pi*df["month"]/12)

# Weekday dummy (no drop_first)
df = pd.get_dummies(df, columns=["weekday"], prefix="weekday")

# Convert dummy columns to float
for col in df.columns:
    if col.startswith("weekday_"):
        df[col] = df[col].astype(float)

# Final feature list
feature_cols = ["month_sin", "month_cos", "year"] + \
               [c for c in df.columns if c.startswith("weekday_")]

# Build X, y
X = df[feature_cols].apply(pd.to_numeric, errors="coerce").astype(float)
X = sm.add_constant(X)
y = pd.to_numeric(df["noise_count"], errors="coerce").astype(float)

# Fit model
model = sm.OLS(y, X, missing="drop").fit()
expected_cols = model.model.exog_names  # true column order

# ================================
# User chooses a date
# ================================
st.subheader("Pick a Date to Predict")

selected_date = st.date_input("Prediction date", datetime(2025, 1, 1))

# ================================
# Build prediction dataframe
# ================================
pred_df = pd.DataFrame({"date": [pd.to_datetime(selected_date)]})
pred_df["year"] = pred_df["date"].dt.year
pred_df["month"] = pred_df["date"].dt.month
pred_df["weekday"] = pred_df["date"].dt.weekday

pred_df["month_sin"] = np.sin(2*np.pi*pred_df["month"]/12)
pred_df["month_cos"] = np.cos(2*np.pi*pred_df["month"]/12)

pred_df = pd.get_dummies(pred_df, columns=["weekday"], prefix="weekday")

# Ensure all weekday columns exist
for col in expected_cols:
    if col not in pred_df.columns:
        pred_df[col] = 0.0

# Convert all to float
pred_df = pred_df[expected_cols].astype(float)

# ================================
# Single-day prediction
# ================================
prediction = model.predict(pred_df)[0]
prstd, iv_l, iv_u = wls_prediction_std(model, pred_df)

st.subheader("Prediction for Selected Date")
st.metric("Predicted Noise Complaints", f"{prediction:.1f}")

p25 = prediction - 0.675 * prstd[0]
p75 = prediction + 0.675 * prstd[0]

st.write(f"**25th percentile:** {p25:.1f}")
st.write(f"**75th percentile:** {p75:.1f}")
st.write(f"**95% CI:** [{iv_l[0]:.1f}, {iv_u[0]:.1f}]")
st.write(f"**Prediction Std Error:** {prstd[0]:.2f}")

# ================================
# Feature Contributions
# ================================
st.subheader("Feature Contribution Breakdown")

coef = model.params
vals = pred_df.iloc[0]

contrib = coef * vals
contrib_df = contrib.reset_index()
contrib_df.columns = ["feature", "contribution"]

# drop constant
contrib_df = contrib_df[contrib_df["feature"] != "const"]

# sort
contrib_df["absval"] = contrib_df["contribution"].abs()
contrib_df = contrib_df.sort_values("absval", ascending=False)

chart_contrib = alt.Chart(contrib_df).mark_bar().encode(
    x=alt.X("contribution:Q", title="Contribution"),
    y=alt.Y("feature:N", sort="-x"),
    tooltip=["feature", "contribution"]
).properties(width=700, height=350)

st.altair_chart(chart_contrib, use_container_width=True)
st.dataframe(contrib_df)

# ================================
# 30-Day Forecast
# ================================
st.subheader("Next 30 Days Forecast")

# 30-Day Forecast (fix)
future_dates = pd.date_range(selected_date, periods=30)
future_df = pd.DataFrame({"date": future_dates})

future_df["year"] = future_df["date"].dt.year
future_df["month"] = future_df["date"].dt.month
future_df["weekday"] = future_df["date"].dt.weekday

future_df["month_sin"] = np.sin(2*np.pi*future_df["month"]/12)
future_df["month_cos"] = np.cos(2*np.pi*future_df["month"]/12)

future_df = pd.get_dummies(future_df, columns=["weekday"], prefix="weekday")

# ensure all training columns exist
for col in expected_cols:
    if col not in future_df.columns:
        future_df[col] = 0.0

# extract correct exog for prediction
future_exog = future_df[expected_cols].astype(float)

# prediction
pred_30 = model.predict(future_exog)
future_df["prediction"] = pred_30

# prediction std & CI - must use exog WITHOUT prediction column
prstd_30, iv_l_30, iv_u_30 = wls_prediction_std(model, future_exog)

future_df["lower"] = iv_l_30
future_df["upper"] = iv_u_30


plot_df = pd.DataFrame({
    "date": future_dates,
    "prediction": future_df["prediction"],
    "lower": future_df["lower"],
    "upper": future_df["upper"]
})

# Altair plot
line_pred = alt.Chart(plot_df).mark_line().encode(
    x="date:T",
    y="prediction:Q",
    tooltip=["date:T", "prediction:Q"]
)

band_ci = alt.Chart(plot_df).mark_area(opacity=0.25).encode(
    x="date:T",
    y="lower:Q",
    y2="upper:Q"
)

st.altair_chart(band_ci + line_pred, use_container_width=True)

st.caption("This model captures seasonality and weekday effects but does not include autoregressive dynamics.")
