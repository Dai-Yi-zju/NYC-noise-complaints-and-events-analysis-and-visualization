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
This predictor uses **log-linear regression models** to forecast NYC daily noise complaints.

**Baseline Model:** Uses seasonal patterns (month sine/cosine), long-term trend (normalized year), and weekday dummy variables.

**Improved Model:** Adds temporal dependencies including lag-1 (previous day), lag-7 (same day last week), and moving averages (7-day and 30-day) to better capture short-term patterns and trends.

Note that events are not included as predictors due to their limited explanatory power shown in previous analyses.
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
df = df.sort_values("date").reset_index(drop=True)

df["y_log"] = np.log1p(df["noise_count"])

weekday_cols = [c for c in df.columns if c.startswith("weekday_")]
feature_cols_baseline = ["month_sin", "month_cos", "year_norm"] + weekday_cols
exog_cols_baseline = ["const"] + feature_cols_baseline

X_baseline = df[feature_cols_baseline]
X_baseline = sm.add_constant(X_baseline, has_constant="add")
X_baseline = X_baseline[exog_cols_baseline].astype(float)

y = df["y_log"]
model_baseline = sm.OLS(y, X_baseline).fit()

df["lag_1"] = df["y_log"].shift(1)
df["lag_7"] = df["y_log"].shift(7)

df["ma_7"] = df["noise_count"].shift(1).rolling(window=7, min_periods=1).mean()
df["ma_30"] = df["noise_count"].shift(1).rolling(window=30, min_periods=1).mean()
df["ma_7_log"] = np.log1p(df["ma_7"])
df["ma_30_log"] = np.log1p(df["ma_30"])

feature_cols_improved = (
    ["month_sin", "month_cos", "year_norm"] + 
    weekday_cols + 
    ["lag_1", "lag_7", "ma_7_log", "ma_30_log"]
)
exog_cols_improved = ["const"] + feature_cols_improved

df_clean = df.dropna(subset=["lag_1", "lag_7", "ma_7_log", "ma_30_log"]).copy()

X_improved = df_clean[feature_cols_improved]
X_improved = sm.add_constant(X_improved, has_constant="add")
X_improved = X_improved[exog_cols_improved].astype(float)

y_improved = df_clean["y_log"]
model_improved = sm.OLS(y_improved, X_improved).fit()
st.markdown("---")
st.subheader("📊 Model Performance Comparison")

y_pred_baseline = model_baseline.predict(X_baseline)
y_pred_baseline_orig = np.expm1(y_pred_baseline)
y_actual_baseline = df["noise_count"].values

mae_baseline = np.mean(np.abs(y_pred_baseline_orig - y_actual_baseline))
rmse_baseline = np.sqrt(np.mean((y_pred_baseline_orig - y_actual_baseline) ** 2))
mape_baseline = np.mean(np.abs((y_actual_baseline - y_pred_baseline_orig) / (y_actual_baseline + 1))) * 100

y_pred_improved = model_improved.predict(X_improved)
y_pred_improved_orig = np.expm1(y_pred_improved)
y_actual_improved = df_clean["noise_count"].values

mae_improved = np.mean(np.abs(y_pred_improved_orig - y_actual_improved))
rmse_improved = np.sqrt(np.mean((y_pred_improved_orig - y_actual_improved) ** 2))
mape_improved = np.mean(np.abs((y_actual_improved - y_pred_improved_orig) / (y_actual_improved + 1))) * 100
st.markdown("**Baseline Model (Simple Log-Linear)**")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("R²", f"{model_baseline.rsquared:.3f}")
with col2:
    st.metric("MAE", f"{mae_baseline:.1f}")
with col3:
    st.metric("RMSE", f"{rmse_baseline:.1f}")
with col4:
    st.metric("MAPE", f"{mape_baseline:.1f}%")

st.markdown("**Improved Model (with Lag Features & Moving Averages)**")
col5, col6, col7, col8 = st.columns(4)
with col5:
    improvement_r2 = ((model_improved.rsquared - model_baseline.rsquared) / model_baseline.rsquared) * 100
    st.metric("R²", f"{model_improved.rsquared:.3f}", f"{improvement_r2:+.1f}%")
with col6:
    improvement_mae = ((mae_baseline - mae_improved) / mae_baseline) * 100
    st.metric("MAE", f"{mae_improved:.1f}", f"{improvement_mae:+.1f}%")
with col7:
    improvement_rmse = ((rmse_baseline - rmse_improved) / rmse_baseline) * 100
    st.metric("RMSE", f"{rmse_improved:.1f}", f"{improvement_rmse:+.1f}%")
with col8:
    improvement_mape = ((mape_baseline - mape_improved) / mape_baseline) * 100
    st.metric("MAPE", f"{mape_improved:.1f}%", f"{improvement_mape:+.1f}%")

df_sorted = df.sort_values("date").copy()
df_sorted["predicted_baseline"] = np.expm1(model_baseline.predict(X_baseline))
df_sorted["actual"] = df_sorted["noise_count"]

df_clean_sorted = df_clean.sort_values("date").copy()
df_clean_sorted["predicted_improved"] = np.expm1(model_improved.predict(X_improved))
df_clean_sorted["actual"] = df_clean_sorted["noise_count"]

recent_df_baseline = df_sorted.tail(90).copy()
recent_df_improved = df_clean_sorted.tail(90).copy()
plot_baseline = (
    alt.Chart(recent_df_baseline)
    .mark_line(point=True, color=BRIGHT_BLUE, opacity=0.7)
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("actual:Q", title="Noise Complaints"),
        tooltip=["date:T", "actual:Q"],
    )
    + alt.Chart(recent_df_baseline)
    .mark_line(point=True, color="#888888", opacity=0.7, strokeDash=[5, 5])
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("predicted_baseline:Q", title="Noise Complaints"),
        tooltip=["date:T", "predicted_baseline:Q"],
    )
).properties(
    width=700,
    height=250,
    title="Baseline Model: Actual vs Predicted (Last 90 Days)"
).resolve_scale(y="shared")

# Improved model plot
plot_improved = (
    alt.Chart(recent_df_improved)
    .mark_line(point=True, color=BRIGHT_BLUE, opacity=0.7)
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("actual:Q", title="Noise Complaints"),
        tooltip=["date:T", "actual:Q"],
    )
    + alt.Chart(recent_df_improved)
    .mark_line(point=True, color=BRIGHT_ORANGE, opacity=0.7, strokeDash=[5, 5])
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("predicted_improved:Q", title="Noise Complaints"),
        tooltip=["date:T", "predicted_improved:Q"],
    )
).properties(
    width=700,
    height=250,
    title="Improved Model: Actual vs Predicted (Last 90 Days)"
).resolve_scale(y="shared")

st.altair_chart(plot_baseline, use_container_width=True)
st.altair_chart(plot_improved, use_container_width=True)

with st.expander("ℹ️ Model Explanation", expanded=False):
    st.markdown("""
    **Baseline Model:**
    - Uses **log-linear regression**: `log(noise_count + 1) = β₀ + β₁×features + ε`
    - Features: seasonal (sin/cos), year trend, weekday dummies
    - Simple but interpretable
    
    **Improved Model:**
    - Same log-linear structure with **additional features**:
      - **lag_1**: Previous day's log(noise_count) - captures day-to-day dependencies
      - **lag_7**: Same day last week's log(noise_count) - captures weekly patterns
      - **ma_7_log**: 7-day moving average (log scale) - smooths short-term fluctuations
      - **ma_30_log**: 30-day moving average (log scale) - captures longer-term trends
    - Better captures temporal dependencies and patterns
    - Predictions are iterative (each day uses previous predictions)
    
    **Limitations:**
    - Still assumes linear relationships (could use non-linear models)
    - No holiday effects
    - OLS assumes independent errors (time series may have autocorrelation)
    """)

st.markdown("---")
st.subheader("📆 Pick a Date for Prediction")

col_date, col_model = st.columns([2, 1])
with col_date:
    selected_date = st.date_input("Prediction date", datetime(2025, 1, 1))
with col_model:
    model_choice = st.selectbox("Model", ["Improved Model", "Baseline Model"], index=0)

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

if model_choice == "Baseline Model":
    pred_exog = pred[feature_cols_baseline]
    pred_exog = sm.add_constant(pred_exog, has_constant="add")
    pred_exog = pred_exog[exog_cols_baseline].astype(float)
    
    log_pred = model_baseline.predict(pred_exog)[0]
    prstd, iv_l, iv_u = wls_prediction_std(model_baseline, pred_exog)
    
    y_pred = np.expm1(log_pred)
    y_low = np.expm1(iv_l[0])
    y_up = np.expm1(iv_u[0])
    
    model_used = model_baseline
    feature_cols_used = feature_cols_baseline
    
else:
    pred_date = pd.to_datetime(selected_date)
    
    prev_date = pred_date - pd.Timedelta(days=1)
    prev_data = df[df["date"] == prev_date]
    if len(prev_data) > 0:
        pred["lag_1"] = prev_data["y_log"].iloc[0]
    else:
        pred["lag_1"] = df["y_log"].mean()
    
    week_ago_date = pred_date - pd.Timedelta(days=7)
    week_ago_data = df[df["date"] == week_ago_date]
    if len(week_ago_data) > 0:
        pred["lag_7"] = week_ago_data["y_log"].iloc[0]
    else:
        pred["lag_7"] = df["y_log"].mean()
    
    recent_data = df[df["date"] < pred_date].tail(30)
    if len(recent_data) >= 7:
        pred["ma_7"] = recent_data.tail(7)["noise_count"].mean()
        pred["ma_7_log"] = np.log1p(pred["ma_7"])
    else:
        pred["ma_7_log"] = np.log1p(df["noise_count"].mean())
    
    if len(recent_data) >= 30:
        pred["ma_30"] = recent_data["noise_count"].mean()
        pred["ma_30_log"] = np.log1p(pred["ma_30"])
    else:
        pred["ma_30_log"] = np.log1p(df["noise_count"].mean())
    
    pred_exog = pred[feature_cols_improved]
    pred_exog = sm.add_constant(pred_exog, has_constant="add")
    pred_exog = pred_exog[exog_cols_improved].astype(float)
    
    log_pred = model_improved.predict(pred_exog)[0]
    prstd, iv_l, iv_u = wls_prediction_std(model_improved, pred_exog)
    
    y_pred = np.expm1(log_pred)
    y_low = np.expm1(iv_l[0])
    y_up = np.expm1(iv_u[0])
    
    model_used = model_improved
    feature_cols_used = feature_cols_improved

st.subheader("🔔 Predicted Noise Complaints")
st.metric("Predicted Complaints", f"{y_pred:.1f}")
st.write(f"**95% Confidence Interval:** {y_low:.1f} – {y_up:.1f}")
st.write(f"Prediction Std Error (log scale): {prstd[0]:.3f}")
st.caption(f"Using: {model_choice}")

st.markdown("---")
st.subheader("📊 Feature Contribution Breakdown (Log Scale)")

coef = model_used.params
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

if model_choice == "Baseline Model":
    future_exog = future[feature_cols_baseline]
    future_exog = sm.add_constant(future_exog, has_constant="add")
    future_exog = future_exog[exog_cols_baseline].astype(float)
    
    log_preds = model_baseline.predict(future_exog)
    prstd_30, iv_l_30, iv_u_30 = wls_prediction_std(model_baseline, future_exog)
    
    future["pred"] = np.expm1(log_preds)
    future["lower"] = np.expm1(iv_l_30)
    future["upper"] = np.expm1(iv_u_30)
    
else:
    predictions = []
    lower_bounds = []
    upper_bounds = []
    
    last_date = pd.to_datetime(selected_date) - pd.Timedelta(days=1)
    recent_historical = df[df["date"] <= last_date].tail(30).copy()
    
    for idx, row in future.iterrows():
        pred_date = row["date"]
        
        if idx == 0:
            prev_data = df[df["date"] == last_date]
            if len(prev_data) > 0:
                lag_1_val = prev_data["y_log"].iloc[0]
            else:
                lag_1_val = df["y_log"].mean()
        else:
            lag_1_val = np.log1p(predictions[-1])
        
        week_ago_date = pred_date - pd.Timedelta(days=7)
        week_ago_data = df[df["date"] == week_ago_date]
        if len(week_ago_data) > 0:
            lag_7_val = week_ago_data["y_log"].iloc[0]
        elif idx >= 7:
            lag_7_val = np.log1p(predictions[idx - 7])
        else:
            lag_7_val = df["y_log"].mean()
        
        if idx < 7:
            ma_7_data = list(recent_historical.tail(7 - idx)["noise_count"]) + predictions
            ma_7_val = np.log1p(np.mean(ma_7_data))
        else:
            ma_7_data = predictions[idx - 6:idx + 1]
            ma_7_val = np.log1p(np.mean(ma_7_data))
        
        if idx < 30:
            ma_30_data = list(recent_historical.tail(30 - idx)["noise_count"]) + predictions
            ma_30_val = np.log1p(np.mean(ma_30_data))
        else:
            ma_30_data = predictions[idx - 29:idx + 1]
            ma_30_val = np.log1p(np.mean(ma_30_data))
        
        pred_row = pd.DataFrame({
            "month_sin": [row["month_sin"]],
            "month_cos": [row["month_cos"]],
            "year_norm": [row["year_norm"]],
            "lag_1": [lag_1_val],
            "lag_7": [lag_7_val],
            "ma_7_log": [ma_7_val],
            "ma_30_log": [ma_30_val]
        })
        
        for col in weekday_cols:
            if col in row.index and row[col] == 1:
                pred_row[col] = 1.0
            else:
                pred_row[col] = 0.0
        
        pred_exog_row = pred_row[feature_cols_improved]
        pred_exog_row = sm.add_constant(pred_exog_row, has_constant="add")
        pred_exog_row = pred_exog_row[exog_cols_improved].astype(float)
        
        log_pred = model_improved.predict(pred_exog_row)[0]
        prstd_row, iv_l_row, iv_u_row = wls_prediction_std(model_improved, pred_exog_row)
        
        predictions.append(np.expm1(log_pred))
        lower_bounds.append(np.expm1(iv_l_row[0]))
        upper_bounds.append(np.expm1(iv_u_row[0]))
    
    future["pred"] = predictions
    future["lower"] = lower_bounds
    future["upper"] = upper_bounds

plot_df = future[["date", "pred", "lower", "upper"]]

band_ci = (
    alt.Chart(plot_df)
    .mark_area(color=BRIGHT_BLUE, opacity=0.25)
    .encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %d", labelAngle=-45)),
        y="lower:Q",
        y2="upper:Q",
    )
)

line_pred = (
    alt.Chart(plot_df)
    .mark_line(color=BRIGHT_ORANGE)
    .encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %d", labelAngle=-45)),
        y="pred:Q",
        tooltip=[alt.Tooltip("date:T", format="%B %d, %Y"), "pred:Q"],
    )
    .properties(width=700, height=350)
)

st.altair_chart(band_ci + line_pred, use_container_width=True)
