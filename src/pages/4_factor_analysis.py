import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from datetime import timedelta
import shap
import matplotlib.pyplot as plt

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("📉 Factors Associated with Daily Noise Complaints in NYC")
st.markdown("""
This page analyzes how temporal and behavioral factors (month, weekday, year, event frequency) 
are associated with the **daily number** of NYC 311 noise complaints.

Use the time window below to focus on a specific period (e.g., recent years or summer months).
""")

df = pd.read_parquet("data/daily_event_noise.parquet")

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.day_name()

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

df = pd.get_dummies(df, columns=["weekday"], drop_first=True)

st.markdown("---")
st.subheader("🔎 Choose Analysis Window")

min_d = df["date"].dt.date.min()
max_d = df["date"].dt.date.max()
default_start = max_d - timedelta(days=365)

col_f1, col_f2 = st.columns(2)

with col_f1:
    selected = st.date_input(
        "Date range (only days in this window are used)",
        (default_start, max_d),
        min_value=min_d,
        max_value=max_d,
    )

with col_f2:
    st.write(
        "Focus on a shorter period (e.g., last year or a specific time span) to see if\n"
        "the relationship between **events** and **noise** becomes clearer."
    )

if isinstance(selected, tuple) and len(selected) == 2:
    start_d, end_d = selected
else:
    start_d = end_d = selected

df_f = df[
    (df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)
].copy()

if df_f.empty:
    st.warning("No data available in the selected date range.")
    st.stop()

st.caption(
    f"Rows in analysis window: {len(df_f):,} | "
    f"From {start_d.isoformat()} to {end_d.isoformat()}"
)

st.markdown("---")
st.subheader("📊 Correlation Analysis (Filtered Window)")

corr_cols = [
    "noise_count",
    "event_count",
    "month",
    "year",
] + [c for c in df_f.columns if c.startswith("weekday_")]

corr_df = df_f[corr_cols].corr()

corr_long = (
    corr_df.reset_index()
    .melt("index", var_name="variable", value_name="value")
)

chart_corr = (
    alt.Chart(corr_long)
    .mark_rect(stroke="#111111", strokeWidth=0.3)
    .encode(
        x=alt.X("variable:N", title="Variable"),
        y=alt.Y("index:N", title="Variable"),
        color=alt.Color(
            "value:Q",
            title="Correlation",
            scale=alt.Scale(
                scheme="redyellowblue",
                domain=[-1, 1],
            ),
        ),
        tooltip=["index", "variable", alt.Tooltip("value:Q", format=".3f")],
    )
    .properties(
        width=700,
        height=500,
        title="Correlation Heatmap (Noise, Events, and Time Features)",
    )
)

st.altair_chart(chart_corr, use_container_width=True)

st.markdown("---")
st.subheader("🧮 OLS Regression: Factors Associated with Noise Complaints")

feature_cols = ["event_count", "month_sin", "month_cos", "year"] + [
    c for c in df_f.columns if c.startswith("weekday_")
]

available_cols = [col for col in feature_cols if col in df_f.columns]

X = df_f[available_cols].copy().astype(float)
y = df_f["noise_count"].copy().astype(float)

valid_idx = X.index[X.notna().all(axis=1) & y.notna()]
X = X.loc[valid_idx]
y = y.loc[valid_idx]

X = sm.add_constant(X)
model = sm.OLS(y, X).fit()

with st.expander("🔍 Model Diagnostics", expanded=False):
    st.write(f"**Features included in model:** {list(X.columns)}")
    st.write(f"**Number of observations:** {len(X):,}")
    st.write("**Note:** `weekday_Friday` is not included because it serves as the reference category. All other weekday coefficients are interpreted relative to Friday.")

st.subheader("1️⃣ Coefficient Plot")

coef_df = pd.DataFrame(
    {
        "feature": model.params.index,
        "coef": model.params.values,
        "pvalue": model.pvalues.values,
    }
)
coef_df = coef_df[coef_df["feature"] != "const"]
coef_df["significant"] = coef_df["pvalue"] < 0.05

if "event_count"  in coef_df["feature"].values:
    event_row = coef_df[coef_df["feature"] == "event_count"].iloc[0]
    st.caption(f"💡 event_count coefficient: {event_row['coef']:.6f}, p-value: {event_row['pvalue']:.6f}")

chart_coef = (
    alt.Chart(coef_df)
    .mark_bar()
    .encode(
        x=alt.X("coef:Q", title="Coefficient (on noise-count scale)"),
        y=alt.Y("feature:N", sort="-x", title="Feature"),
        color=alt.Color(
            "significant:N",
            title="Significant (p < 0.05)",
            scale=alt.Scale(
                domain=[True, False],
                range=[BRIGHT_BLUE, "#D3D3D3"],
            ),
        ),
        tooltip=[
            "feature",
            alt.Tooltip("coef:Q", title="Coefficient", format=".3f"),
            alt.Tooltip("pvalue:Q", title="p-value", format=".3g"),
        ],
    )
    .properties(width=700, height=400, title="Regression Coefficients")
)

st.altair_chart(chart_coef, use_container_width=True)

st.markdown("---")
st.subheader("2️⃣ Feature Statistical Significance")

coef_df["neg_log_p"] = -np.log10(coef_df["pvalue"])

chart_p = (
    alt.Chart(coef_df)
    .mark_bar()
    .encode(
        x=alt.X("neg_log_p:Q", title="-log10(p-value)"),
        y=alt.Y("feature:N", sort="-x", title="Feature"),
        color=alt.Color(
            "significant:N",
            title="Significant (p < 0.05)",
            scale=alt.Scale(
                domain=[True, False],
                range=[BRIGHT_ORANGE, "#D3D3D3"],
            ),
        ),
        tooltip=[
            "feature",
            alt.Tooltip("pvalue:Q", title="p-value", format=".3g"),
            alt.Tooltip("neg_log_p:Q", title="-log10(p)", format=".2f"),
        ],
    )
    .properties(width=700, height=400, title="Feature Statistical Significance")
)

threshold_df = pd.DataFrame({"x": [-np.log10(0.05)]})
threshold_line = (
    alt.Chart(threshold_df)
    .mark_rule(color=BRIGHT_ORANGE, strokeDash=[4, 4])
    .encode(x="x:Q")
)

if "event_count" in coef_df["feature"].values:
    event_row = coef_df[coef_df["feature"] == "event_count"].iloc[0]
    st.caption(f"💡 event_count: coefficient = {event_row['coef']:.6f}, p-value = {event_row['pvalue']:.6f}, -log10(p) = {event_row['neg_log_p']:.3f}")

st.altair_chart(chart_p + threshold_line, use_container_width=True)

st.markdown("---")
st.subheader("3️⃣ Feature Importance (SHAP Values)")


X_shap = X.drop(columns=['const']) if 'const' in X.columns else X
feature_names = X_shap.columns.tolist()
coefficients = model.params[feature_names].values
feature_means = X_shap.mean().values

max_samples = 500
if len(X_shap) > max_samples:
    sample_idx = np.random.choice(len(X_shap), max_samples, replace=False)
    X_sample = X_shap.iloc[sample_idx]
    st.caption(f"Note: SHAP values calculated on {max_samples} randomly sampled observations for performance.")
else:
    X_sample = X_shap

shap_values = (X_sample.values - feature_means) * coefficients

mean_abs_shap = np.abs(shap_values).mean(axis=0)

shap_importance_df = pd.DataFrame({
    'feature': feature_names,
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=False)

shap_chart = (
    alt.Chart(shap_importance_df)
    .mark_bar(color=BRIGHT_BLUE)
    .encode(
        x=alt.X('mean_abs_shap:Q', title='Mean SHAP Value'),
        y=alt.Y('feature:N', sort='-x', title='Feature'),
        tooltip=[
            'feature',
            alt.Tooltip('mean_abs_shap:Q', title='Mean |SHAP|', format='.3f')
        ]
    )
    .properties(width=700, height=400, title='Feature Importance (Mean Absolute SHAP Values)')
)

st.altair_chart(shap_chart, use_container_width=True)

st.markdown("**SHAP Summary Plot (Beeswarm):**")
st.markdown("This plot shows how each feature value affects the model output. Each point represents one observation.")

intercept = model.params.get('const', 0)
base_value = intercept + (coefficients * feature_means).sum()

shap_explanation = shap.Explanation(
    values=shap_values,
    base_values=np.full(len(X_sample), base_value),
    data=X_sample.values,
    feature_names=feature_names
)
        
fig = plt.figure(figsize=(10, 6))
shap.plots.beeswarm(shap_explanation, show=False, plot_size=None)
fig.set_size_inches(10, 6)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

dw_value = durbin_watson(model.resid)

st.markdown("---")
st.subheader("📝 Takeaways")


st.markdown(f"""
- **Weekend and seasonality dominate**: Saturday/Sunday and monthly seasonal features have the largest, most significant coefficients. This indicates that human activity patterns strongly drive daily noise complaint volumes.
- **Clear upward trend**: The positive and significant `year` coefficient shows that noise complaints have been rising steadily over time.
- **Events have only a weak association**: The coefficient for `event_count` is small and not statistically significant, suggesting that permitted events do **not** meaningfully increase daily noise complaints.
- **Associational model**: Durbin–Watson ≈ {dw_value:.3f} indicates autocorrelation, so the model describes relationships rather than serving as a forecasting tool.""")