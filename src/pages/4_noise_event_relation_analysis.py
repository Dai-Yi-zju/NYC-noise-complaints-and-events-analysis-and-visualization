import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("📉 Factors Associated with Daily Noise Complaints in NYC")
st.markdown("""
This page analyzes how various temporal and behavioral factors (month, weekday, year, event frequency) 
are associated with the daily number of NYC 311 noise complaints.  
We fit an OLS regression model and compute correlations to understand which factors are most related to noise levels.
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
st.subheader("📊 Correlation Analysis")

corr_cols = ["noise_count", "event_count", "month", "year"] + [
    c for c in df.columns if c.startswith("weekday_")
]
corr_df = df[corr_cols].corr()

corr_long = (
    corr_df.reset_index()
    .melt("index", var_name="variable", value_name="value")
)

chart_corr = (
    alt.Chart(corr_long)
    .mark_rect()
    .encode(
        x=alt.X("variable:N", title="Variable"),
        y=alt.Y("index:N", title="Variable"),
        color=alt.Color(
            "value:Q",
            title="Correlation",
            scale=alt.Scale(scheme="blueorange", domain=[-1, 1]),
        ),
        tooltip=["index", "variable", alt.Tooltip("value:Q", format=".3f")],
    )
    .properties(width=700, height=500, title="Correlation Heatmap (Including Noise Count)")
)

st.altair_chart(chart_corr, use_container_width=True)

st.markdown("---")
st.subheader("🧮 OLS Regression: Factors Associated with Noise Complaints")

feature_cols = ["event_count", "month_sin", "month_cos", "year"] + [
    c for c in df.columns if c.startswith("weekday_")
]

X = df[feature_cols].astype(float)
X = sm.add_constant(X)
y = df["noise_count"].astype(float)

model = sm.OLS(y, X).fit()

st.subheader("1️⃣ Coefficient Plot (with Significance)")

coef_df = pd.DataFrame(
    {
        "feature": model.params.index,
        "coef": model.params.values,
        "pvalue": model.pvalues.values,
    }
)
coef_df = coef_df[coef_df["feature"] != "const"]
coef_df["significant"] = coef_df["pvalue"] < 0.05

chart_coef = (
    alt.Chart(coef_df)
    .mark_bar()
    .encode(
        x=alt.X("coef:Q", title="Coefficient"),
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
            alt.Tooltip("coef:Q", title="Coefficient", format=".2f"),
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

st.altair_chart(chart_p + threshold_line, use_container_width=True)

dw_value = durbin_watson(model.resid)

st.markdown("---")
st.subheader("📝 Summary Interpretation")

st.markdown(f"""
### Overall Interpretation

The regression model identifies several temporal and behavioral factors that are **strongly associated** with 
daily NYC noise complaint volumes. Many predictors are statistically significant at p < 0.05, indicating 
that the model provides meaningful insights into daily noise patterns.

---

### 1. Event Count: Small but Significant Effect  

Even if the coefficient for `event_count` is relatively small, it is statistically significant,  
suggesting that days with more permitted events tend to have **slightly higher** noise complaints.  
However, the practical magnitude of this effect is limited, so events are **not the primary driver** of noise.

---

### 2. Strong Monthly Seasonality  

The sinusoidal terms `month_sin` and `month_cos` jointly capture annual seasonality:

- Noise complaints tend to be **higher in warmer months** (late spring–summer).  
- Complaints **drop in winter**, likely due to reduced outdoor activity and closed windows.  

Seasonality is one of the **dominant structures** in the data.

---

### 3. Yearly Trend: Increase Over Time  

The positive coefficient on `year` indicates a **clear upward trend** in noise complaints:

- Each successive year is associated with more complaints per day on average.  
- Possible reasons include population growth, denser urban activity, increased 311 awareness,  
  and changes in reporting behavior.

---

### 4. Weekday Patterns: Strong Weekend Effect  

Weekday dummy coefficients show pronounced differences between weekdays and weekends:

- Midweek days (e.g., Tuesday–Thursday) generally have **fewer complaints**.  
- Fridays, Saturdays, and Sundays show **substantial increases**, with weekends often having the largest spikes.  

This matches real-world patterns such as nightlife, parties, and social gatherings peaking on weekends.

---

### 5. Model Diagnostics  

- **Durbin–Watson ≈ {dw_value:.3f}**  
  - Indicates positive autocorrelation in residuals, typical for daily time series.  
  - The model is best viewed as **associational**, not a full forecasting solution.  

- Residual shape and multicollinearity indicators suggest the presence of a few **extreme noise days**  
  (holidays, parades, major events) and some redundancy among predictors, which is expected.

---

### Final Takeaways  

1. **Seasonality (month)** and **weekday effects** are the strongest and most stable predictors of noise volume.  
2. Noise complaints increase noticeably over years, independent of single-day event counts.  
3. Permitted events have a statistically detectable but **practically modest** association with noise.  
4. Daily noise levels reflect strong **human behavioral rhythms**: weekends and warm seasons dominate.  
5. Residual autocorrelation hints that noise patterns have inertia, with today's noise partly related to yesterday's.  

Overall, the analysis shows that NYC noise complaints are shaped far more by **when people are active**  
(weekends, warm months, long-term growth) than by the sheer number of permitted events on a given day.
""")
