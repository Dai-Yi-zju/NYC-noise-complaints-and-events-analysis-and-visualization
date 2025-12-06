# TODO
# Do city events, for example film, affect the number of noise complaints?
# Which kinds of city events affect noise complaints most?

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import re

st.title("NYC Permitted Events Explorer")
st.markdown("Explore NYC permitted events over time. Filter by year–month and borough.")


df_event = pd.read_parquet("data/event.parquet")

df_event = df_event.copy()

df_event['start_dt'] = pd.to_datetime(df_event['Start Date/Time'], errors='coerce')
df_event['end_dt']   = pd.to_datetime(df_event['End Date/Time'], errors='coerce')
df_event = df_event.dropna(subset=['start_dt'])  

df_event['yearmonth'] = df_event['start_dt'].dt.to_period('M').dt.to_timestamp()
df_event['hour']      = df_event['start_dt'].dt.hour
df_event['weekday']   = df_event['start_dt'].dt.day_name()

df_event['borough']    = df_event['Event Borough'].astype(str).str.strip()
df_event['event_type'] = df_event['Event Type'].astype(str).str.strip()

unique_locations = df_event['Event Location'].nunique()

st.write(f"Unique Event Locations: {unique_locations:,}")

def extract_first_int(s):
    if pd.isna(s): 
        return np.nan
    m = re.search(r'\d+', str(s))
    return int(m.group()) if m else np.nan

df_event['community_board_num'] = df_event['Community Board'].apply(extract_first_int)
df_event['police_precinct_num'] = df_event['Police Precinct'].apply(extract_first_int)

st.subheader("Filters")
col1, _, col2 = st.columns([3,1,3])

with col1:
    min_ym_e = df_event['yearmonth'].min()
    max_ym_e = df_event['yearmonth'].max()
    ym_range_e = st.slider(
        "Filter by Year–Month (Events)",
        min_value=min_ym_e.to_pydatetime(),
        max_value=max_ym_e.to_pydatetime(),
        value=(min_ym_e.to_pydatetime(), max_ym_e.to_pydatetime()),
        format="YYYY-MM",
        key="event_ym_slider"
    )

with col2:
    all_boroughs = [b for b in sorted(df_event['borough'].dropna().unique().tolist()) if b and b.lower() != 'nan']
    borough_sel = st.multiselect(
        "Filter by Borough",
        options=all_boroughs,
        default=[],
        key="event_borough_multiselect"
    )

mask_time_e = (df_event['yearmonth'] >= pd.to_datetime(ym_range_e[0]).replace(day=1)) & \
              (df_event['yearmonth'] <= pd.to_datetime(ym_range_e[1]).replace(day=1))
new_ev = df_event.loc[mask_time_e].copy()

if len(borough_sel) == 0:
    borough_sel = all_boroughs
new_ev = new_ev[new_ev['borough'].isin(borough_sel)]

st.subheader("Visualizations")

# 1) Event Type Frequency
ev_type = (
    new_ev.groupby('event_type', as_index=False)
          .size().rename(columns={'size':'n'})
          .sort_values('n', ascending=False)
)
ev_type_topk = ev_type.head(15)

chart_evtype = alt.Chart(ev_type_topk).mark_bar().encode(
    x=alt.X('n:Q', title='Number of Events'),
    y=alt.Y('event_type:N', sort='-x', title='Event Type'),
    tooltip=[alt.Tooltip('event_type:N', title='Event Type'),
             alt.Tooltip('n:Q', title='Count')]
).properties(title='Top Event Types', width=600, height=350)
st.altair_chart(chart_evtype, use_container_width=True)

# 2) Events by Start Hour
ev_hour = (
    new_ev.groupby('hour', as_index=False)
          .size().rename(columns={'size':'n'})
          .sort_values('hour')
)
chart_ev_hour = alt.Chart(ev_hour).mark_bar().encode(
    x=alt.X('hour:O', title='Start Hour of Day'),
    y=alt.Y('n:Q', title='Number of Events'),
    tooltip=[alt.Tooltip('hour:O', title='Hour'), alt.Tooltip('n:Q', title='Count')]
).properties(title='Events by Start Hour of Day', width=600, height=300)
st.altair_chart(chart_ev_hour, use_container_width=True)

# 3) Events by Day of Week
weekday_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
ev_week = (
    new_ev.groupby('weekday', as_index=False)
          .size().rename(columns={'size':'n'})
)
ev_week['weekday'] = pd.Categorical(ev_week['weekday'], categories=weekday_order, ordered=True)
ev_week = ev_week.sort_values('weekday')

chart_ev_week = alt.Chart(ev_week).mark_bar().encode(
    x=alt.X('weekday:N', sort=weekday_order, title='Day of Week'),
    y=alt.Y('n:Q', title='Number of Events'),
    tooltip=[alt.Tooltip('weekday:N', title='Day'), alt.Tooltip('n:Q', title='Count')]
).properties(title='Events by Day of Week', width=600, height=300)
st.altair_chart(chart_ev_week, use_container_width=True)

# 4) Monthly Trend
ev_month = (
    new_ev.groupby('yearmonth', as_index=False)
          .size().rename(columns={'size':'n'})
          .sort_values('yearmonth')
)
chart_ev_month = alt.Chart(ev_month).mark_line(point=True).encode(
    x=alt.X('yearmonth:T', title='Year–Month'),
    y=alt.Y('n:Q', title='Number of Events'),
    tooltip=[alt.Tooltip('yearmonth:T', title='Year–Month'),
             alt.Tooltip('n:Q', title='Count')]
).properties(title='Monthly Trend of Events', width=700, height=320)
st.altair_chart(chart_ev_month, use_container_width=True)

st.caption(f"Event records after filters: {len(new_ev):,}")
