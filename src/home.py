import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import os


if not os.path.exists("data/daily_event_noise.parquet"):
    df_daily = pd.read_parquet("https://drive.google.com/uc?export=download&id=1_pJ-kl7MXeIBRFE02leC3RHP0ljbfmy8")
    df_daily.to_parquet("data/daily_event_noise.parquet", index=False)
else:
    df_daily = pd.read_parquet("data/daily_event_noise.parquet")

if not os.path.exists("data/noise.parquet"):
    df_noise = pd.read_parquet("https://huggingface.co/datasets/yutengz/05839_Proj_Noise/resolve/main/noise.parquet")
    df_noise.to_parquet("data/noise.parquet", index=False)
else:
    df_noise = pd.read_parquet("data/noise.parquet")

if not os.path.exists("data/event.parquet"):
    df_event = pd.read_parquet("https://drive.google.com/uc?export=download&id=1PVScCOxN0DbTwN1s9NotFSOA43snLrSz")
    df_event.to_parquet("data/event.parquet", index=False)
else:
    df_event = pd.read_parquet("data/event.parquet")




st.header("Data Samples")

df_noise = pd.read_parquet("data/noise.parquet")
st.write("Noise Data Sample:")
st.dataframe(df_noise.head())

df_event = pd.read_parquet("data/event.parquet")
st.write("Event Data Sample:")
st.dataframe(df_event.head())

"""
streamlit run src/home.py
"""
