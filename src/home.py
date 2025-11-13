import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.header("Data Samples")

df_noise = pd.read_parquet("data/noise.parquet")
st.write("Noise Data Sample:")
st.dataframe(df_noise.head())

df_event = pd.read_parquet("data/event.parquet")
st.write("Event Data Sample:")
st.dataframe(df_event.head())

# streamlit run src/home.py
