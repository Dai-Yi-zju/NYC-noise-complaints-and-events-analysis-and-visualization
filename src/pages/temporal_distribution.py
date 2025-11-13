import streamlit as st
import pandas as pd
import altair as alt
from datetime import date, timedelta

st.header("🎧 Temporal Distribution of Noise Complaints")

df = pd.read_parquet("data/noise.parquet", columns=["Created Date"])
df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
df = df.dropna(subset=["Created Date"]).copy()

# Date filter (default = latest 1 year)
min_d = df["Created Date"].dt.date.min()
max_d = df["Created Date"].dt.date.max()
today = date.today()
if max_d > today:
    max_d = today
default_start = max(min_d, max_d - timedelta(days=365))
selected = st.date_input("📅 Date range", (default_start, max_d), min_value=min_d, max_value=max_d)
if isinstance(selected, tuple) and len(selected) == 2:
    start_d, end_d = selected
else:
    start_d = end_d = selected

hour_min, hour_max = st.slider(
    "⏰ Hour range (optional)", 0, 23, (0, 23),
    help="Limit analysis to certain hours of the day"
)

# Filter data based on user input
fdf = df[
    (df["Created Date"].dt.date >= start_d) &
    (df["Created Date"].dt.date <= end_d)
].copy()
fdf["hour"] = fdf["Created Date"].dt.hour
fdf = fdf[(fdf["hour"] >= hour_min) & (fdf["hour"] <= hour_max)].copy()

fdf["dow_num"] = fdf["Created Date"].dt.dayofweek
fdf["dow_name"] = fdf["Created Date"].dt.day_name()
fdf["is_weekend"] = fdf["dow_num"] >= 5
fdf["month_num"] = fdf["Created Date"].dt.month
fdf["month"] = fdf["Created Date"].dt.month_name()

if fdf.empty:
    st.warning("No data in selected range.")
    st.stop()

# ==================== Hourly Trend ====================
st.subheader("1️⃣ Hourly Trend of Complaints")
hourly_counts = fdf.groupby("hour", as_index=False).size().rename(columns={"size": "count"})

hour_chart = (
    alt.Chart(hourly_counts)
    .mark_area(interpolate="monotone", color="#1f77b4", opacity=0.7)
    .encode(
        x=alt.X("hour:O", title="Hour of Day"),
        y=alt.Y("count:Q", title="Number of Complaints"),
        tooltip=["hour", "count"]
    )
    .interactive()
    .properties(width=700, height=320)
)
st.altair_chart(hour_chart, use_container_width=True)

# ==================== Weekday vs Weekend ====================
st.subheader("2️⃣ Weekday vs Weekend")
weekend_counts = fdf.groupby("is_weekend", as_index=False).size().rename(columns={"size": "count"})
weekend_counts["Day Type"] = weekend_counts["is_weekend"].map({True: "Weekend", False: "Weekday"})

pie_chart = (
    alt.Chart(weekend_counts)
    .mark_arc(innerRadius=60)
    .encode(
        theta=alt.Theta("count:Q", title=None),
        color=alt.Color(
            "Day Type:N",
            title="Day Type",
            scale=alt.Scale(domain=["Weekday", "Weekend"], range=["#1f77b4", "#ff7f0e"])
        ),
        tooltip=["Day Type", "count"]
    )
    .properties(width=420, height=300)
)
st.altair_chart(pie_chart, use_container_width=False)

# ==================== Day of Week Pattern ====================
st.subheader("3️⃣ Day of Week Pattern")
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_counts = (
    fdf.groupby(["dow_num", "dow_name"], as_index=False)
    .size()
    .rename(columns={"size": "count"})
    .sort_values("dow_num")
)
dow_counts["dow_name"] = pd.Categorical(dow_counts["dow_name"], categories=dow_order, ordered=True)

dow_chart = (
    alt.Chart(dow_counts)
    .mark_bar(color="#1f77b4")
    .encode(
        x=alt.X("dow_name:N", sort=dow_order, title="Day of Week"),
        y=alt.Y("count:Q", title="Number of Complaints"),
        tooltip=["dow_name", "count"]
    )
    .properties(width=700, height=320)
)
st.altair_chart(dow_chart, use_container_width=True)

# ==================== Monthly Trend ====================
st.subheader("4️⃣ Monthly Trend")
monthly_counts = (
    fdf.groupby(["month_num", "month"], as_index=False)
    .size()
    .rename(columns={"size": "count"})
    .sort_values("month_num")
)
month_chart = (
    alt.Chart(monthly_counts)
    .mark_line(point=alt.OverlayMarkDef(color="#1f77b4", size=50), color="#ff7f0e", interpolate="monotone")
    .encode(
        x=alt.X("month:N", sort=list(monthly_counts["month"]), title="Month"),
        y=alt.Y("count:Q", title="Number of Complaints"),
        tooltip=["month", "count"]
    )
    .interactive()
    .properties(width=700, height=320)
)
st.altair_chart(month_chart, use_container_width=True)
