import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import os

st.title("📣 NYC Noise Complaints Explorer")

st.markdown("""
<div style="font-size:17px; line-height:1.6">

Welcome to our interactive dashboard that explores **New York City’s noise environment**.  
This project combines two public datasets:

- **🌆 NYC 311 Noise Complaints**: 7.8 million records of noise-related service requests  
- **🎪 NYC Permitted Events**: 32 million records of public events across the city  

By aligning complaint times, event schedules, and NYC's geographic data, we investigate:

- **When** noise complaints peak (hourly, weekly, monthly patterns)  
- **Where** noise hotspots occur across ZIP codes and neighborhoods  
- **Which types of city events** (e.g., film shoots, block parties, festivals) are associated with increased noise activity  

Our dashboard provides clean and interactive visualizations that reveal the **temporal trends**,  
**spatial distributions**, and **event–noise interactions** shaping NYC's soundscape.

Below is a brief overview of the datasets used in this project. Use the sidebar to begin exploring each analysis module.  
</div>
""", unsafe_allow_html=True)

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

if not os.path.exists("data/event_with_location.parquet"):
    df_event_with_location = pd.read_parquet("https://drive.google.com/uc?export=download&id=1IGt7AitLlZbQk3s04M4ji6u4hI0WJPl-")
    df_event_with_location.to_parquet("data/event_with_location.parquet", index=False)


st.markdown("---")
df_noise = pd.read_parquet("data/noise.parquet")
st.write("NYC 311 Noise Complaints Data Sample:")
st.dataframe(df_noise.head())

df_event = pd.read_parquet("data/event.parquet")
st.write("NYC Permitted Events Data Sample:")
st.dataframe(df_event.head())

# streamlit run src/home.py

