import streamlit as st

st.set_page_config(page_title="Spatial Distribution", page_icon="🗺️")

import pandas as pd
import numpy as np
import altair as alt

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("🗺️ Spatial Distribution of Noise Complaints")

df = pd.read_parquet("data/noise.parquet")

df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
df["Incident Zip"] = pd.to_numeric(
    df.get("Incident Zip") if "Incident Zip" in df.columns else df.get("Incident Zip".lower(), None),
    errors="coerce",
)

df = df.dropna(subset=["Created Date", "Incident Zip"])
df["Incident Zip"] = df["Incident Zip"].astype(int)

st.markdown("---")
st.subheader("🔎 Filter Records")

col1, col2 = st.columns(2)

with col1:
    min_date = df["Created Date"].min()
    max_date = df["Created Date"].max()

    start_date, end_date = st.slider(
        "Date range",
        min_value=min_date.to_pydatetime(),
        max_value=max_date.to_pydatetime(),
        value=(min_date.to_pydatetime(), max_date.to_pydatetime()),
        format="YYYY-MM-DD",
    )

with col2:
    filtered_df = df[(df["Created Date"] >= start_date) & (df["Created Date"] <= end_date)]

    zip_counts = filtered_df.groupby("Incident Zip").size().reset_index(name="count")

    centroids = (
        filtered_df.dropna(subset=["Latitude", "Longitude"])
        .groupby("Incident Zip", as_index=False)
        .agg(latitude=("Latitude", "mean"), longitude=("Longitude", "mean"))
    )

    merged = pd.merge(zip_counts, centroids, on="Incident Zip", how="inner")

    min_cases = int(merged["count"].min())
    max_cases = int(merged["count"].max())
    case_min, case_max = st.slider(
        "Complaints per ZIP",
        min_value=min_cases,
        max_value=max_cases,
        value=(min_cases, max_cases),
    )

merged = merged[(merged["count"] >= case_min) & (merged["count"] <= case_max)].copy()
merged["size_scaled"] = merged["count"] * 0.005

st.markdown("---")

st.subheader("🗺️ Map of ZIP codes with noise complaints")
st.markdown(
    "This interactive map shows NYC 311 noise complaints aggregated by ZIP code. "
    "Filter by the incident date range and by the number of complaints per ZIP. "
    "The size of each point represents the volume of complaints in that ZIP code."
)

st.map(
    merged.rename(columns={"latitude": "lat", "longitude": "lon"}),
    latitude="lat",
    longitude="lon",
    size="size_scaled",
    color=[255, 140, 0, 200],
)

st.caption(
    f"ZIPs displayed: {merged.shape[0]} | "
    f"Complaints in range: {case_min}-{case_max} | "
    f"Total records (date-filtered): {len(filtered_df):,}"
)

st.markdown("---")

st.subheader("Key takeaways")
total_complaints = int(filtered_df.shape[0])
active_zips = int(zip_counts.shape[0])
busiest_zip = zip_counts.sort_values("count", ascending=False).head(1)
busiest_zip_label = (
    f"{int(busiest_zip['Incident Zip'].iloc[0])}"
    if not busiest_zip.empty
    else "—"
)
metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
metric_col_1.metric("Complaints in date range", f"{total_complaints:,}")
metric_col_2.metric("ZIP codes with complaints", str(active_zips))
metric_col_3.metric("Busiest ZIP", busiest_zip_label)

if "Borough" in filtered_df.columns:
    st.subheader("1️⃣ Complaints by Borough")
    borough_counts = (
        filtered_df.dropna(subset=["Borough"])
        .groupby("Borough", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
    )
    if not borough_counts.empty:
        borough_chart = (
            alt.Chart(borough_counts)
            .mark_arc(innerRadius=60)
            .encode(
                theta=alt.Theta("count:Q", title=None),
                color=alt.Color(
                    "Borough:N",
                    title="Borough",
                    scale=alt.Scale(
                        range=[
                            "#FF6B6B",  # red
                            "#FFB347",  # orange
                            "#FFD93D",  # yellow
                            "#1DD1A1",  # green
                            "#00BFFF",  # blue
                            "#9B5DE5",  # purple
                        ]
                    ),
                ),
                tooltip=["Borough", "count"],
            )
            .properties(width=420, height=300)
        )
        st.altair_chart(borough_chart, use_container_width=True)
    else:
        st.info("Borough information is unavailable for the current selection.")

st.subheader("2️⃣ Top ZIP codes by number of complaints")
top_zip_counts = zip_counts.sort_values("count", ascending=False).head(10)
zip_chart = (
    alt.Chart(top_zip_counts)
    .mark_bar(color=BRIGHT_BLUE)
    .encode(
        x=alt.X("count:Q", title="Number of complaints"),
        y=alt.Y("Incident Zip:O", sort="-x", title="ZIP code"),
        tooltip=[
            alt.Tooltip("Incident Zip:O", title="ZIP"),
            alt.Tooltip("count:Q", title="Complaints"),
        ],
    )
    .properties(height=320)
)
st.altair_chart(zip_chart, use_container_width=True)

if "Street Name" in filtered_df.columns:
    st.subheader("3️⃣ Top Streets by Number of Complaints")
    street_counts = (
        filtered_df.dropna(subset=["Street Name"])
        .groupby("Street Name", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
        .head(10)
    )
    if not street_counts.empty:
        street_chart = (
            alt.Chart(street_counts)
            .mark_bar(color=BRIGHT_ORANGE)
            .encode(
                x=alt.X("count:Q", title="Number of complaints"),
                y=alt.Y("Street Name:N", sort="-x", title="Street"),
                tooltip=[
                    alt.Tooltip("Street Name:N", title="Street"),
                    alt.Tooltip("count:Q", title="Complaints"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(street_chart, use_container_width=True)
    else:
        st.info("No street-level information after filtering.")

