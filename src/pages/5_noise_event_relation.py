import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

BRIGHT_BLUE = "#00BFFF"
BRIGHT_ORANGE = "#FF8C00"

st.header("🧩 Temporal Relationship Between Noise Complaints and Events")

st.markdown(
"""
From the previous analyses, we observed that the number of **NYC permitted events** don't appear to influence the number of **311 noise complaints**.
This page investigates whether this is True on a **spatial level**. 
            
We:
- Aggregate both datasets onto small **lat/lon grid cells**
- Count how many **noise complaints** and **events** fall into each cell
- Visualize them on a map and with a scatter plot to see if **more events → more noise**
""")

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

col1, col2, col3 = st.columns([2, 1, 1])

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
        "Spatial resolution (lat/lon decimals)",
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

grid = grid[(grid["noise_count"] > 0) | (grid["event_count"] > 0)].copy()

if grid.empty:
    st.info("No spatial data available for the selected filters.")
else:
    grid["lat"] = grid["lat_bin"]
    grid["lon"] = grid["lon_bin"]

    st.markdown("---")
    st.subheader("🗺️ Map display filters")

    col_a, col_b = st.columns(2)

    max_event_for_slider = int(grid["event_count"].max())
    max_noise_for_slider = int(grid["noise_count"].max())

    with col_a:
        min_events_for_map = st.slider(
            "Minimum events per grid cell (for map)",
            min_value=0,
            max_value=max_event_for_slider if max_event_for_slider > 0 else 0,
            value=1 if max_event_for_slider >= 1 else 0,
            step=1,
            help="Hide cells with very few events so high-event areas stand out.",
        )

    with col_b:
        min_noise_for_map = st.slider(
            "Minimum noise complaints per grid cell (for map)",
            min_value=0,
            max_value=max_noise_for_slider if max_noise_for_slider > 0 else 0,
            value=0,
            step=1,
            help="Optionally hide cells with very few noise complaints.",
        )

    grid_vis = grid[
        (grid["event_count"] >= min_events_for_map)
        & (grid["noise_count"] >= min_noise_for_map)
    ].copy()

    st.subheader("🗺️ Map: Noise Complaints vs Events by Location Grid")
    st.markdown("""
Each point represents a small **lat/lon grid cell**:

- **Point size** ∝ number of noise complaints  
- **Point color** ∝ number of events  

Use the sliders above to focus on high-activity areas.
""")

    if grid_vis.empty:
        st.info("No cells remain after applying the map display filters.")
    else:
        max_noise = grid_vis["noise_count"].max()
        if max_noise > 0:
            grid_vis["size_scaled"] = np.sqrt(grid_vis["noise_count"] / max_noise) * 40.0
        else:
            grid_vis["size_scaled"] = 10.0

        max_event = grid_vis["event_count"].max()
        blue_rgb = (0, 191, 255)
        orange_rgb = (255, 140, 0)

        def event_to_color(c: float):
            if max_event <= 0:
                return [180, 180, 180, 180]
            t = c / max_event
            r = int(blue_rgb[0] + (orange_rgb[0] - blue_rgb[0]) * t)
            g = int(blue_rgb[1] + (orange_rgb[1] - blue_rgb[1]) * t)
            b = int(blue_rgb[2] + (orange_rgb[2] - blue_rgb[2]) * t)
            return [r, g, b, 200]

        grid_vis["color"] = grid_vis["event_count"].astype(float).apply(event_to_color)

        map_df = grid_vis.rename(
            columns={"lat": "lat", "lon": "lon", "size_scaled": "size"}
        )[["lat", "lon", "size", "color"]]

        st.map(
            map_df,
            latitude="lat",
            longitude="lon",
            size="size",
            color="color",
        )

        st.caption(
            f"Grid cells (after map filters): {grid_vis.shape[0]} | "
            f"Noise complaints in date range: {int(noise_f.shape[0]):,} | "
            f"Events in date range: {int(event_f.shape[0]):,} | "
            f"Event type: {'All' if event_type_sel == '(All event types)' else event_type_sel}"
        )

st.markdown("---")
st.subheader("📈 Scatter: Do Areas with More Events Have More Noise?")

if grid.empty:
    st.info("No grid cells available for correlation under the current filters.")
else:
    grid_corr = grid.copy()
    grid_corr["noise_count"] = grid_corr["noise_count"].astype(float)
    grid_corr["event_count"] = grid_corr["event_count"].astype(float)

    if grid_corr["event_count"].sum() == 0:
        st.info("There are no events in the selected range/type, so correlation is not meaningful.")
    elif grid_corr.shape[0] < 2:
        st.info("Not enough grid cells to compute a meaningful correlation.")
    else:
        corr = grid_corr[["noise_count", "event_count"]].corr().iloc[0, 1]
        st.write(
            f"**Pearson correlation between noise_count and event_count (per grid cell):** `{corr:.3f}`"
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
                title="Grid-level relationship between events and noise complaints",
            )
        )

        st.altair_chart(scatter, use_container_width=True)

#         st.markdown("""
# If the points tend to rise from **bottom-left** to **top-right** and the correlation is positive,  
# it suggests that areas with more **events** also tend to have more **noise complaints**.

# If the cloud of points is flat or the correlation is near zero,  
# then events may **not** be strongly associated with noise at this spatial resolution.
# """)
