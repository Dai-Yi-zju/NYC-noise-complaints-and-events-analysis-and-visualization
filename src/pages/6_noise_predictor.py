import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from datetime import datetime
import altair as alt
from statsmodels.sandbox.regression.predstd import wls_prediction_std

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("🔮 NYC Noise Complaint Predictor")
st.markdown("""
This predictor uses a **log-linear regression model** to forecast NYC daily noise complaints.
The model incorporates:

- **Seasonality** (month sine/cosine)
- **Long-term trend** (normalized year)
- **Weekday effects**
            
Note that events are not included as predictors here due to their limited explanatory power illustrated in previous analyses.
""")

df = pd.read_parquet("data/daily_event_noise.parquet")

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.weekday

year_mean = df["year"].mean()
df["year_norm"] = df["year"] - year_mean

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

df = pd.get_dummies(df, columns=["weekday"], prefix="weekday")

df["y_log"] = np.log1p(df["noise_count"])

weekday_cols = [c for c in df.columns if c.startswith("weekday_")]
feature_cols = ["month_sin", "month_cos", "year_norm"] + weekday_cols
exog_cols = ["const"] + feature_cols

X = df[feature_cols]
X = sm.add_constant(X, has_constant="add")
X = X[exog_cols].astype(float)

y = df["y_log"]

model = sm.OLS(y, X).fit()

st.markdown("---")
st.subheader("📆 Pick a Date for Prediction")

selected_date = st.date_input("Prediction date", datetime(2025, 1, 1))

st.markdown("---")

pred = pd.DataFrame({"date": [pd.to_datetime(selected_date)]})
pred["year"] = pred["date"].dt.year
pred["year_norm"] = pred["year"] - year_mean
pred["month"] = pred["date"].dt.month
pred["weekday"] = pred["date"].dt.weekday

pred["month_sin"] = np.sin(2 * np.pi * pred["month"] / 12)
pred["month_cos"] = np.cos(2 * np.pi * pred["month"] / 12)
pred = pd.get_dummies(pred, columns=["weekday"], prefix="weekday")

for col in weekday_cols:
    if col not in pred.columns:
        pred[col] = 0.0

pred_exog = pred[feature_cols]
pred_exog = sm.add_constant(pred_exog, has_constant="add")
pred_exog = pred_exog[exog_cols].astype(float)

log_pred = model.predict(pred_exog)[0]
prstd, iv_l, iv_u = wls_prediction_std(model, pred_exog)

y_pred = np.expm1(log_pred)
y_low = np.expm1(iv_l[0])
y_up = np.expm1(iv_u[0])

st.subheader("🔔 Predicted Noise Complaints")
st.metric("Predicted Complaints", f"{y_pred:.1f}")
st.write(f"**95% Confidence Interval:** {y_low:.1f} – {y_up:.1f}")
st.write(f"Prediction Std Error (log scale): {prstd[0]:.3f}")

st.markdown("---")
st.subheader("📊 Feature Contribution Breakdown (Log Scale)")

coef = model.params
vals = pred_exog.iloc[0]

contrib = coef * vals
contrib_df = contrib.reset_index()
contrib_df.columns = ["feature", "contribution"]
contrib_df = contrib_df[contrib_df["feature"] != "const"]
contrib_df["absval"] = contrib_df["contribution"].abs()
contrib_df = contrib_df.sort_values("absval", ascending=False)

chart_contrib = (
    alt.Chart(contrib_df)
    .mark_bar(color=BRIGHT_BLUE)
    .encode(
        x=alt.X("contribution:Q", title="Contribution (log scale)"),
        y=alt.Y("feature:N", sort="-x", title="Feature"),
        tooltip=["feature", "contribution"],
    )
    .properties(width=700, height=350)
)
st.altair_chart(chart_contrib, use_container_width=True)
st.dataframe(contrib_df[["feature", "contribution"]])

st.markdown("---")
st.subheader("📅 Next 30 Days Forecast")

future_dates = pd.date_range(selected_date, periods=30)
future = pd.DataFrame({"date": future_dates})

future["year"] = future["date"].dt.year
future["year_norm"] = future["year"] - year_mean
future["month"] = future["date"].dt.month
future["weekday"] = future["date"].dt.weekday

future["month_sin"] = np.sin(2 * np.pi * future["month"] / 12)
future["month_cos"] = np.cos(2 * np.pi * future["month"] / 12)
future = pd.get_dummies(future, columns=["weekday"], prefix="weekday")

for col in weekday_cols:
    if col not in future.columns:
        future[col] = 0.0

future_exog = future[feature_cols]
future_exog = sm.add_constant(future_exog, has_constant="add")
future_exog = future_exog[exog_cols].astype(float)

log_preds = model.predict(future_exog)
prstd_30, iv_l_30, iv_u_30 = wls_prediction_std(model, future_exog)

future["pred"] = np.expm1(log_preds)
future["lower"] = np.expm1(iv_l_30)
future["upper"] = np.expm1(iv_u_30)

plot_df = future[["date", "pred", "lower", "upper"]]

band_ci = (
    alt.Chart(plot_df)
    .mark_area(color=BRIGHT_BLUE, opacity=0.25)
    .encode(
        x="date:T",
        y="lower:Q",
        y2="upper:Q",
    )
)

line_pred = (
    alt.Chart(plot_df)
    .mark_line(color=BRIGHT_ORANGE)
    .encode(
        x="date:T",
        y="pred:Q",
        tooltip=["date:T", "pred:Q"],
    )
    .properties(width=700, height=350)
)

st.altair_chart(band_ci + line_pred, use_container_width=True)
