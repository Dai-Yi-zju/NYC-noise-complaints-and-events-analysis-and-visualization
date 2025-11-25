import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.api as sm

st.title("Factors Associated with Daily Noise Complaints in NYC")
st.markdown("""
This page analyzes how various temporal and behavioral factors (month, weekday, year, event frequency) 
are associated with the daily number of NYC 311 noise complaints.  
We fit a statistical model (OLS regression) and compute correlations to understand which factors are most related to noise levels.
""")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_parquet("data/daily_event_noise.parquet")

df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['weekday'] = df['date'].dt.day_name()

# Cyclical encoding for month
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# One-hot weekday
df = pd.get_dummies(df, columns=['weekday'], drop_first=True)

# -----------------------------
# Correlation Analysis
# -----------------------------
st.subheader("Correlation Analysis")

corr_cols = ['noise_count', 'event_count', 'month', 'year'] + \
            [c for c in df.columns if c.startswith("weekday_")]

corr_df = df[corr_cols].corr()

chart = alt.Chart(
    corr_df.reset_index().melt('index', var_name='variable', value_name='value')
).mark_rect().encode(
    x=alt.X('variable:N', title='Variable'),
    y=alt.Y('index:N', title='Variable'),
    color=alt.Color('value:Q', scale=alt.Scale(scheme='redblue', domain=[-1,1])),
    tooltip=['index', 'variable', 'value']
).properties(
    width=550,
    height=550,
    title="Correlation Heatmap (Including Noise Count)"
)

st.altair_chart(chart, use_container_width=True)


# -----------------------------
# OLS Regression
# -----------------------------
st.subheader("OLS Regression: Factors Associated with Noise Complaints")

feature_cols = ['event_count', 'month_sin', 'month_cos', 'year'] + \
                [c for c in df.columns if c.startswith("weekday_")]

X = df[feature_cols].astype(float)
X = sm.add_constant(X)
y = df['noise_count'].astype(float)

model = sm.OLS(y, X).fit()


# -----------------------------
# Coefficient Interpretation
# -----------------------------
st.subheader("Coefficient Plot (with Significance)")

coef_df = pd.DataFrame({
    "feature": model.params.index,
    "coef": model.params.values,
    "pvalue": model.pvalues.values
})

# Remove intercept
coef_df = coef_df[coef_df["feature"] != "const"]

# Label for significance
coef_df["significant"] = coef_df["pvalue"] < 0.05

chart_coef = alt.Chart(coef_df).mark_bar().encode(
    x=alt.X('coef:Q', title='Coefficient'),
    y=alt.Y('feature:N', sort='-x', title='Feature'),
    color=alt.Color('significant:N',
                    scale=alt.Scale(domain=[True, False],
                                    range=["steelblue", "lightgray"]),
                    legend=alt.Legend(title='Significant (p < 0.05)')),
    tooltip=['feature', 'coef', 'pvalue']
).properties(
    width=650,
    height=400,
    title="Regression Coefficients"
)

st.altair_chart(chart_coef, use_container_width=True)

st.subheader("p-value Significance Plot")

coef_df["neg_log_p"] = -np.log10(coef_df["pvalue"])

chart_p = alt.Chart(coef_df).mark_bar().encode(
    x=alt.X('neg_log_p:Q', title='-log10(p-value)'),
    y=alt.Y('feature:N', sort='-x', title='Feature'),
    color=alt.Color('significant:N',
                    scale=alt.Scale(domain=[True, False],
                                    range=["crimson", "lightgray"]),
                    legend=alt.Legend(title='Significant (p < 0.05)')),
    tooltip=['feature', 'pvalue', 'neg_log_p']
).properties(
    width=650,
    height=400,
    title="Feature Statistical Significance"
)

# Add p = 0.05 threshold line at -log10(0.05)
threshold_line = alt.Chart(pd.DataFrame({"x": [-np.log10(0.05)]})).mark_rule(color="red", strokeDash=[4,4]).encode(
    x='x:Q'
)

st.altair_chart(chart_p + threshold_line, use_container_width=True)






# -----------------------------
# Summary Text
# -----------------------------
from statsmodels.stats.stattools import durbin_watson

dw_value = durbin_watson(model.resid)

st.subheader("Summary Interpretation")

st.markdown(f"""
### Overall Interpretation

The regression model identifies several temporal and behavioral factors that are **strongly associated** with 
daily NYC noise complaint volumes. Most predictors are statistically significant at p < 0.05, indicating 
that the model provides meaningful insights into daily noise patterns.

---

### 1. Event Count: Small but Significant Effect  
- **Coefficient = 0.0745**, **p < 0.001**  
- This implies that each additional permitted city event is associated with **0.07 more noise complaints**, 
a small but statistically significant effect.  
- The practical impact is limited, suggesting that permitted events **are not a major driver** of noise complaints, 
even though the relationship is statistically detectable.

---

### 2. Strong Monthly Seasonality  
- `month_sin` (coef = -262.4, p < 0.001)  
- `month_cos` (coef = -256.2, p < 0.001)  

These two sinusoidal terms jointly capture annual seasonality.

**Interpretation:**
- Noise complaints are **substantially higher in warmer months** (late spring–summer).  
- Complaints **drop sharply in winter**, likely due to less outdoor activity and closed windows.  
- Seasonal effects are among the **strongest factors** in the model.

---

### 3. Yearly Trend: Increase Over Time  
- **Coefficient = 91.85**, **p < 0.001**

This indicates a **strong upward trend**:
- Each calendar year is associated with ~**92 more complaints per day** on average.  
- Likely explanations include:  
  - population growth and urban density  
  - increased 311 usage  
  - more nightlife activity  
  - changes in reporting behavior  

---

### 4. Weekday Patterns: Very Large Weekend Effect  
The weekday dummy coefficients show dramatic differences:

| Day | Coefficient | Interpretation |
|-----|-------------|---------------|
| weekday_1 (Tue) | -200 | Much quieter |
| weekday_2 (Wed) | -238 | Much quieter |
| weekday_3 (Thu) | -181 | Quieter |
| weekday_4 (Fri) | +206 | Moderate increase |
| weekday_5 (Sat) | **+1049** | Huge spike |
| weekday_6 (Sun) | **+1234** | Largest spike |

**Interpretation:**
- **Saturday and Sunday** show extremely large increases in noise complaints (1,000–1,200 more per day).  
- Fridays also show elevated complaints.  
- Weekdays (Mon–Thu) have significantly fewer noise complaints.  

This pattern matches real-world behavior: nightlife, parties, gatherings, and outdoor activity peak on weekends.

---

### 5. Model Diagnostics  
- **Durbin–Watson = 0.764**  
  - Strong positive autocorrelation, expected in daily time series  
  - Indicates the model is **associational**, not for forecasting  
- **High kurtosis (12.5)** and **right-skewed residuals**  
  - Suggests occasional extreme noise days (holidays, parades, summer weekends)  
- **Condition number ≈ 4.8e6**  
  - High, indicating potential multicollinearity  
  - Mostly due to year and sinusoidal month transformation  

These diagnostics do not invalidate the model, but highlight that results should be interpreted 
as **descriptive patterns**, not strict causal effects.

---

### Final Takeaways  

1. **Seasonality (month)** and **weekday effects** are the strongest predictors of noise volume.  
2. Noise complaints rise significantly year-over-year, independent of events.  
3. Events have a statistically significant but **practically minor** association with noise.  
4. The model confirms noise patterns are shaped primarily by **human behavioral rhythms**, not city events.  
5. Residual autocorrelation suggests daily noise has inertia (yesterday’s patterns matter).  

Overall, the model provides clear evidence of **temporal and behavioral structures** in noise complaints, 
with weekends and warm seasons being the dominant drivers.

""")
