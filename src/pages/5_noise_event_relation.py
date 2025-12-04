import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("🧩 Temporal Relationship Between Noise Complaints and Events")

st.markdown(
"""
Previous statistical pages showed that **`event_count` had almost no effect** on daily noise complaints:
its regression coefficient was tiny and often not statistically significant. This is likely because:

- Daily noise is dominated by strong **temporal patterns** (weekday, month, year).  
- Event counts are relatively **small in magnitude** compared to noise.  
- `event_count` is **highly collinear** with seasonal and behavioral features.

Here we zoom into a **micro-scale spatio-temporal view**:

- Aggregate noise complaints and events into small **latitude/longitude grid cells**  
- Use a common date range for both datasets  
- Keep only cells where **noise and events actually co-exist**  
- Check whether locations with more events also tend to have more noise
"""
)

@st.cache_data(show_spinner=False)
def load_noise():
    df_noise = pd.read_parquet("data/noise.parquet")
    df_noise["Created Date"] = pd.to_datetime(df_noise["Created Date"], errors="coerce")
    return df_noise

@st.cache_data(show_spinner=False)
def load_events():
    df_event = pd.read_parquet("data/event_with_location.parquet")
    df_event["Start Date/Time"] = pd.to_datetime(df_event["Start Date/Time"], errors="coerce")
    df_event["End Date/Time"] = pd.to_datetime(df_event["End Date/Time"], errors="coerce")
    return df_event

df_noise = load_noise()
df_event = load_events()

min_date_noise = df_noise["Created Date"].min()
max_date_noise = df_noise["Created Date"].max()
min_date_event = df_event["Start Date/Time"].min()
max_date_event = df_event["Start Date/Time"].max()

global_min = min(min_date_noise, min_date_event)
global_max = max(max_date_noise, max_date_event)

st.markdown("---")
st.subheader("🔎 Filters")

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    start_date, end_date = st.slider(
        "Date range (applied to both noise complaints and events)",
        min_value=global_min.to_pydatetime(),
        max_value=global_max.to_pydatetime(),
        value=(min_date_noise.to_pydatetime(), max_date_noise.to_pydatetime()),
        format="YYYY-MM-DD",
    )

with col2:
    precision = st.slider(
        "Spatial resolution (latitude/longitude decimals)",
        min_value=2,
        max_value=4,
        value=3,
        help="Higher precision → smaller grid cells (more detailed, but sparser).",
    )

with col3:
    all_types = df_event["Event Type"].dropna().unique().tolist()
    all_types = sorted(all_types)
    event_type_options = ["(All event types)"] + all_types
    event_type_sel = st.selectbox(
        "Event type filter",
        options=event_type_options,
        index=0,
        help="Choose a specific event type or show all.",
    )

noise_f = df_noise[
    (df_noise["Created Date"] >= start_date)
    & (df_noise["Created Date"] <= end_date)
].copy()

event_f = df_event[
    (df_event["Start Date/Time"] <= end_date)
    & (df_event["End Date/Time"] >= start_date)
].copy()

if event_type_sel != "(All event types)":
    event_f = event_f[event_f["Event Type"] == event_type_sel].copy()

noise_f = noise_f.dropna(subset=["Latitude", "Longitude"]).copy()
noise_f["lat_bin"] = noise_f["Latitude"].round(precision)
noise_f["lon_bin"] = noise_f["Longitude"].round(precision)

event_f = event_f.dropna(subset=["mid_lat", "mid_lon"]).copy()
event_f["lat_bin"] = event_f["mid_lat"].round(precision)
event_f["lon_bin"] = event_f["mid_lon"].round(precision)

noise_grid = (
    noise_f.groupby(["lat_bin", "lon_bin"], as_index=False)
    .size()
    .rename(columns={"size": "noise_count"})
)

event_grid = (
    event_f.groupby(["lat_bin", "lon_bin"], as_index=False)
    .size()
    .rename(columns={"size": "event_count"})
)

grid = pd.merge(
    noise_grid,
    event_grid,
    on=["lat_bin", "lon_bin"],
    how="outer",
).fillna(0)

grid = grid[(grid["noise_count"] > 0) & (grid["event_count"] > 0)].copy()

if grid.empty:
    st.info("No grid cells where events and noise complaints overlap under the current filters.")
    st.stop()

grid["lat"] = grid["lat_bin"]
grid["lon"] = grid["lon_bin"]

st.markdown("---")
st.subheader("🗺️ Map: Overlapping Noise Complaints and Events")

with st.expander("ℹ️ How spatial resolution and point sizes work", expanded=False):
    st.markdown("""
    **Spatial Resolution (precision):**
    - Controls how many decimal places are kept for latitude/longitude
    - **precision=2**: ~1.1km × 0.9km grid cells (very large, fewer cells)
    - **precision=3**: ~111m × 89m grid cells (medium, default)
    - **precision=4**: ~11m × 9m grid cells (very small, many cells)
    - Lower precision → larger grid cells → more data points per cell → less variation
    
    **Point Sizes:**
    - Represent the **number of noise complaints** in each grid cell
    - Size = 500 + (noise_count - min) / (max - min) × 500
    - If all cells have the same noise_count (max = min), all points are the same size (500)
    - This happens when spatial resolution is too low (e.g., precision=2) because large grid cells aggregate too much data
    """)

max_noise = float(grid["noise_count"].max())
min_noise = float(grid["noise_count"].min())
max_event = float(grid["event_count"].max())

st.caption(
    f"📊 Noise count stats: min={int(min_noise)}, max={int(max_noise)}, "
    f"unique values={grid['noise_count'].nunique()}, "
    f"grid cells={grid.shape[0]}"
)

blue_rgb = (0, 191, 255)
orange_rgb = (255, 140, 0)

def event_to_color(c: float):
    if max_event <= 0:
        return [180, 180, 180, 120]

    t = (c / max_event) ** 0.6
    r = int(blue_rgb[0] + (orange_rgb[0] - blue_rgb[0]) * t)
    g = int(blue_rgb[1] + (orange_rgb[1] - blue_rgb[1]) * t)
    b = int(blue_rgb[2] + (orange_rgb[2] - blue_rgb[2]) * t)
    alpha = int(120 + 100 * t)
    return [r, g, b, alpha]

grid_for_map = grid.sort_values("event_count").copy()

grid_for_map["color"] = grid_for_map["event_count"].astype(float).apply(event_to_color)

if max_noise > min_noise:
    grid_for_map["size"] = 500.0 + (grid_for_map["noise_count"] - min_noise) / (
        max_noise - min_noise
    ) * 500.0
else:
    grid_for_map["size"] = 500.0

map_df = grid_for_map[["lat", "lon", "size", "color"]]

st.map(
    map_df,
    latitude="lat",
    longitude="lon",
    size="size",
    color="color",
)

st.caption(
    f"Grid cells with both events and noise: {grid.shape[0]} | "
    f"Noise complaints in date range: {int(noise_f.shape[0]):,} | "
    f"Events in date range: {int(event_f.shape[0]):,} | "
    f"Event type: {'All' if event_type_sel == '(All event types)' else event_type_sel} | "
    f"Point size = noise complaints per cell | Point color = events per cell (blue→orange)"
)

st.markdown("From this graph, we can see that while some areas with more events (warmer colors) also have more noise complaints (larger points). However, this is not a significant trend across most locations.")


st.markdown("---")
st.subheader("📈 Scatter: Do Busy Event Areas Have More Noise?")

grid_corr = grid.copy()
grid_corr["noise_count"] = grid_corr["noise_count"].astype(float)
grid_corr["event_count"] = grid_corr["event_count"].astype(float)

if grid_corr.shape[0] < 2:
    st.info("Not enough overlapping grid cells to compute a meaningful correlation.")
else:
    corr = grid_corr[["noise_count", "event_count"]].corr().iloc[0, 1]
    st.write(
        f"**Pearson correlation between noise_count and event_count (per overlapping grid cell):** `{corr:.3f}`"
    )

    scatter = (
        alt.Chart(grid_corr)
        .mark_circle(opacity=0.7)
        .encode(
            x=alt.X("event_count:Q", title="Events per grid cell"),
            y=alt.Y("noise_count:Q", title="Noise complaints per grid cell"),
            size=alt.Size("noise_count:Q", title="Noise complaints", legend=None),
            color=alt.Color(
                "event_count:Q",
                title="Events",
                scale=alt.Scale(scheme="blueorange"),
            ),
            tooltip=[
                alt.Tooltip("event_count:Q", title="Events"),
                alt.Tooltip("noise_count:Q", title="Noise complaints"),
                alt.Tooltip("lat_bin:Q", title="Lat (binned)"),
                alt.Tooltip("lon_bin:Q", title="Lon (binned)"),
            ],
        )
        .properties(
            height=380,
            title="Grid-level relationship between events and noise (overlapping cells only)",
        )
    )

    st.altair_chart(scatter, use_container_width=True)
    
    st.markdown(
        f"From this graph, we can see that there is a **very weak correlation (r={corr:.3f})** between events and noise complaints. Most high-noise areas occur at low event counts , while areas with many events tend to have relatively few noise complaints."
        " This pattern also suggests that permitted events are not a major driver of noise complaints at the grid-cell level."
    )
