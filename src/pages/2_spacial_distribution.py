# TODO
# Are there high-noise communities or streets?


import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.title("Noise Map")
st.markdown("This interactive map shows NYC 311 noise complaints aggregated by ZIP code. "
            "Filter by the incident date range and by the number of complaints per ZIP.")

df = pd.read_parquet("data/noise.parquet")


df['Created Date'] = pd.to_datetime(df['Created Date'], errors='coerce')
df['Incident Zip'] = pd.to_numeric(df.get('Incident Zip') if 'Incident Zip' in df.columns else df.get('Incident Zip'.lower(), None), errors='coerce')

df = df.dropna(subset=['Created Date', 'Incident Zip'])
df['Incident Zip'] = df['Incident Zip'].astype(int)

col1, _, col2 = st.columns([1, 1, 1])

with col1:
    min_date = df['Created Date'].min()
    max_date = df['Created Date'].max()

    start_date, end_date = st.slider(
        "Range",
        min_value=min_date.to_pydatetime(),
        max_value=max_date.to_pydatetime(),
        value=(min_date.to_pydatetime(), max_date.to_pydatetime()),
        format="YYYY-MM-DD"
    )

with col2:
    filtered_df = df[(df['Created Date'] >= start_date) & (df['Created Date'] <= end_date)]

    zip_counts = filtered_df.groupby('Incident Zip').size().reset_index(name='count')

    centroids = (
        filtered_df.dropna(subset=['Latitude','Longitude'])
                   .groupby('Incident Zip', as_index=False)
                   .agg(latitude=('Latitude','mean'),
                        longitude=('Longitude','mean'))
    )

    merged = pd.merge(zip_counts, centroids, on='Incident Zip', how='inner')

    min_cases = int(merged['count'].min())
    max_cases = int(merged['count'].max())
    case_min, case_max = st.slider(
        "How many cases",
        min_value=min_cases,
        max_value=max_cases,
        value=(min_cases, max_cases)
    )

merged = merged[(merged['count'] >= case_min) & (merged['count'] <= case_max)].copy()
merged["size_scaled"] = merged["count"] * 0.005

st.map(
    merged.rename(columns={'latitude':'lat','longitude':'lon'}),
    latitude='lat',
    longitude='lon',
    size='size_scaled',
    color=None
)

st.caption(
    f"ZIPs displayed: {merged.shape[0]} | "
    f"Complaints in range: {case_min}-{case_max} | "
    f"Total records (date-filtered): {len(filtered_df):,}"
)