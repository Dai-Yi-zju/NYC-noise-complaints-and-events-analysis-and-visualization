# Final Project Report

**Video URL**: TODO

Short (~250 words) abstract of the concrete data science problem and how the solutions addresses the problem.

## Introduction

Pollution in noise is a great issue in urban governance, which may affect the living quality and health of communities. New York City, as one of the most flourishing cities, has a vibrant nightlife and frequent commercial activities. As a result, the community suffered from a large amount of noise. NYC 311 provides a long-term dataset of noise complaints over 10 years and related information, such as locations. This gives a chance of understanding the source and patterns of noise in NYC. In addition, NYC has numerous public events, such as markets, celebrations, and festivals, every day. We speculate that these events may influence the city's noise levels.

Previous research has focused solely on noise complaints, exploring the patterns of these complaints. They do not combine the public events and noises. We believe that jointly analyzing the noise complaints data and urban event data can help comprehensively understand the temporal and spatial patterns and provide efficient solutions to noise governance.

The data used in this project comes from 2 datasets. The first is NYC 311 Noise Complaints. It records detailed descriptions of noise events by citizens at different times and locations, along with noise type and latitude/longitude information. The second is NYC Permitted Event Information (Historical). It covers the name, category, location, start and end times, and borough of city events. These data are not only comprehensive but also cover a long period, making them suitable for systematic spatiotemporal exploration and analysis.

Based on the above background, the main research questions of this project include: (1) what patterns do noise complaints exhibit over time, such as their distribution at different times of the day, differences between weekdays and weekends, and trends with months or seasons; (2) in which areas are noise complaints concentrated spatially, and are there significant differences between different Boroughs, ZIP Codes, or community zoning; (3) what are the temporal and spatial distribution patterns of public events in New York City; (4) is there a spatiotemporal correlation between the occurrence of urban events and noise complaints, such as whether the number of noise complaints increases significantly during and around events; and (5) can these patterns provide inspiration for urban governance and public policy.

This project aims to construct an interactive visualization dashboard using Streamlit. The system will be used to analyze the temporal trends, spatial distribution, and potential correlations between noise complaints and urban events in New York City. This project is expected to identify the patterns of noise generation in New York City and further understand the impact of urban events on noise complaints. And finally, provide new data to support better noise management and event planning.

## Related Work

First, we performed basic data cleaning, standardization of format, and filtering. For the event data, we changed the start and end times into `datetime` format. We set filtering criteria based on the earliest and latest times in the dataset, keeping only records occurring within a certain range. Then we removed all missing values. The cleaned data was reindexed and saved as Parquet using Snappy compression format. For the noise data, we also performed similar processing and analyzed the distribution of fields such as complaint type, location category, and city. Considering the needs of subsequent analysis, we selected core fields, including complaint type, latitude and longitude, and administrative division, and got a parquet file.

## Methods

First, we did basic 

## Results

## Discussion

## Future Work

A potential next step is to improve how we align events with complaints. Right now, we only match them by day, but matching at the **hour level** would help us see whether noise spikes happen during the actual period of an event. This finer alignment could reveal effects that are currently obscured.

Another useful extension is to break down events by **type, duration, and scale**. A film shoot, a farmers market, and a marathon race probably have different noise impacts. Adding information such as street closures or estimated attendance would help us understand which kinds of events matter most.

Additionally, adding **contextual variables**, like temperature, rainfall, holidays, or major city celebrations, would also help explain daily noise fluctuations. These factors could be included as control variables in the models to isolate the effect of events more clearly.

Finally, the dashboard could include more **predictive features**. Right now, we only implemented a basic linear regression model. More advanced models, such as random forests or gradient boosting, could be explored to improve prediction accuracy. Besides predicting the number of complaints in some date, we could also predict the likelihood of noise spikes occurring on different times and locations based on upcoming events.

