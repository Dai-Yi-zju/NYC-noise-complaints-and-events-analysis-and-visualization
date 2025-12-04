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
In prior work, some studies use 311 noise complaints [4] as a proxy for urban environmental noise. For example, (Ramphal et al. 2021) [1], leveraging NYC 311 noise complaint data from 2010–2021, found that the most impoverished communities had the fastest growth in noise complaints, especially in the summer. And Another study (Chen et al., 2025) [2] analyzed the relationship between noise complaint rates and urban morphology indicators across multiple spacial and temporal scales, displaying a strong spatiotemporal correlation between morphology and noise.

There are also studies (Zheng et al., 2014) [3] integrating 311 noise complaints with multi-source data such as social media, points of interest (POI), and road networks. Then they used tensor decomposition methods to reconstruct noise pollution levels across different regions and timestamps in New York City.

However, these studies did not analyze it using urban permitted event data as an independent variable, though they utilized 311 noise complaint data. Therefore, they cannot address questions such as the impact of permitted events on noise complaints.

This project firstly aligns NYC Permitted Event Information [5] with 311 noise complaints in both space and time. Then we implemented statistical/modeling and visualization analysis on these two datasets, thus filling the research gap.

## Methods

### Data Processing

First, we performed basic data cleaning, standardization of format, and filtering. For the `event data`, we changed the start and end times into `datetime` format. We set filtering criteria based on the earliest and latest times in the dataset, keeping only records occurring within a certain range. Then we removed all missing values. The cleaned data was reindexed and saved as a parquet file using Snappy compression format. For the `noise` data, we also performed similar processing and analyzed the distribution of fields such as `complaint type` and `location category`. Considering the needs of subsequent analysis, we selected core fields, including `complaint type`, `latitude` and `longitude`, and `administrative division`, and got a parquet file.

### Temporal Pattern Extraction
At first, we aggregate noise complaints by some temporal features including hour, day of the week, and month, to reveal the pattern of urban residents' events, including nighttime peaks and weekend fluctuations. In this mothed, these temporal distributions can help identify stable events patterns before analyzing external factors.

### Spacial Aggregation and Hotspot Mapping
In this part, separate noise complaints are spacially aggregated by ZIP code, street, and administrative district. Then geographic hotspots are displayed using centroid mapping, which allows comparison between different areas. And users can also use interactive filters to focus on specific regions or timestamps.

### Event Analysis

We statistically analyze urban events by event type and other temporal features, like start hour, day of the week, and month, to characterize the temporal structure of public events in New York City. As a result, event analysis can provide important references for determining whether events might influence noise fluctuations.

### Event Location Update

Since many events only include textual location descriptions, like the street name and the description of buildings. In this case, we preprocess and visually inspect them to generate more accurate geographic coordinates with latitude and longitude. After this step, event data can be used more generally and easily in subsequent spatial matching analysis.

### Daily-Level Statistical Analysis

We construct an integrated dataset containing daily noise levels, daily event counts, monthly cyclical features, weekday variables, and long-term trends. 

In this process, Pearson correlation and OLS linear regression analysis are conducted to assess the impact of event frequency and temporal factors on daily noise complaints. Furthermore, we also compute and visualize SHAP values to interpret the contribution of each feature in this model. Actually, in this case, we also tried other machine learning models, like random tree and logistic regression, but other models preformed very bad on this dataset, so we chose the simplest and best model, linear regression to implement daily-level analysis.


### Micro Spatiotemporal Matching Analysis

To capture more localized associations, we divide noise and event coordinates into fine-grained spatial grids and calculate correlations only within grids where both occur. Then This method is used to test whether areas with high event density are more likely to have higher noise levels.

### Noise Prediction Model

We build a log-linear model based on seasonal patterns, weekday effects, and long-term temporal trends to predict daily noise complaint levels. The prediction intervals demonstrate that cyclical characteristics can explain noise variations well, even without including event variables.

### Visualization Architecture

We construct a multi-page Streamlit demo using Altair to support interactive exploration for users. In specific, each page focuses on a specific dimension of above methods: **spacial distribution**,  **temporal distribution**, **events**, **factor analysis**,  **noise event relation**, **noise predictor** and **event update loc**.


## Results

### Temporal Distribution Patterns

To address research questions 1, we analyzed noise complaint distributions across different temporal dimensions. The results from 2024 are shown in Figures 1a and 1b. Hourly analysis reveals clear peaks during evening and nighttime hours. This pattern reflects urban residents' increased sensitivity to noise during rest periods. Weekday versus weekend analysis demonstrates that weekends consistently generate more complaints than weekdays, with Saturday and Sunday showing elevated levels. Day-of-week patterns show a gradual increase from Monday through Friday, peaking on weekends. Monthly trends exhibit strong seasonal variation, with summer months (June-August) showing the highest complaint volumes, likely due to increased outdoor activities and open windows during warmer weather (Figure 1b).

![Temporal Distribution Part 1](../img/final_report/p2_1.png)

*Figure 1a: Hourly trend and weekday/weekend comparison of noise complaints.*

![Temporal Distribution Part 2](../img/final_report/p2_2.png)

*Figure 1b: Day-of-week pattern and monthly seasonal trends of noise complaints.*

### Spatial Distribution Patterns

Addressing research question 4, spatial analysis reveals significant geographic concentration of noise complaints. Interactive mapping shows ZIP code hotspots across NYC, with certain areas accounting for disproportionately high complaint volumes. Borough-level analysis shows uneven distribution across the five boroughs, with some administrative districts experiencing substantially higher complaint rates. The top 10 ZIP codes by complaint volume highlight persistent hotspots, while street-level aggregation identifies specific corridors where noise complaints cluster, suggesting that local urban characteristics—such as commercial density, residential zoning, or transportation infrastructure—may play a more significant role than city-wide events (Figure 2).

![Spatial Distribution](../img/final_report/p1.png)

*Figure 2: Spatial distribution of noise complaints showing ZIP code hotspots, borough shares, top ZIP codes, and most reported streets.*

### Event Patterns

Analysis of permitted events reveals their own distinct temporal structure. The top event types include Farmers Market, Block Party, Sidewalk Sale, and various cultural activities. Events cluster on weekends and during daytime hours (8-10 AM peak), with certain event types occurring more frequently during specific seasons. The monthly event trend shows temporal patterns that partially overlap with noise complaint patterns, yet the relationship between events and complaints requires deeper statistical investigation (Figure 3).

![Event Patterns Part 1](../img/final_report/p3_1.png)

*Figure 3a: Top event types and events by start hour.*

![Event Patterns Part 2](../img/final_report/p3_2.png)

*Figure 3b: Events by day of week and monthly event trend over time.*

### Event-Noise Relationship

To answer research questions 5-6, we examined the relationship between permitted events and noise complaints using multiple approaches. OLS regression analysis on daily-level data shows that event frequency has a statistically insignificant and practically negligible coefficient (p > 0.05), while weekend effects and seasonal patterns dominate variation in daily noise complaints. The regression model reveals that Saturday/Sunday and monthly seasonal features have the largest, most significant coefficients, indicating that human activity patterns strongly drive daily noise complaint volumes. SHAP value analysis confirms that temporal features contribute far more to model predictions than event counts. The model also shows a clear upward trend, with the positive and significant year coefficient indicating that noise complaints have been rising steadily over time (Figure 4).

![Factor Analysis](../img/final_report/p4.png)

*Figure 4: Correlation heatmap, regression coefficients, feature significance, and SHAP values showing weak association between events and noise complaints.*

Micro-scale spatiotemporal matching, aggregating both datasets into fine-grained grid cells (approximately 111m × 89m at default precision), reveals very weak correlations (typically r < 0.1) between event density and noise complaint density at the grid-cell level. Visual inspection of spatial maps and scatter plots shows that high-noise areas often occur independently of event locations, and areas with high event density do not consistently exhibit elevated noise complaint rates (Figure 5). This suggests that permitted events are not a major driver of noise complaints, even at fine spatial scales.

![Noise-Event Spatial Relationship](../img/final_report/p5.png)

*Figure 5: Spatial map and scatter plot showing weak correlation between event density and noise complaint density at grid-cell level.*

### Prediction Model Performance

Our log-linear prediction model demonstrates that temporal patterns alone can effectively forecast daily noise complaint levels. The baseline model, using only seasonal features, weekday effects, and long-term trends, achieves R² ≈ 0.65. An improved model incorporating lag features (previous day, same day last week) and moving averages (7-day and 30-day) shows enhanced accuracy (R² ≈ 0.75), with reduced mean absolute error and root mean squared error. Prediction intervals capture most of the variation in daily noise complaints, and the forecast visualization demonstrates that cyclical temporal characteristics explain noise fluctuations well without requiring event variables (Figure 6).

![Noise Predictor](../img/final_report/p6.png)

*Figure 6: Model performance comparison, actual vs predicted values, and 30-day forecast showing effective prediction using temporal patterns alone.*

## Discussion

The most significant finding is that permitted public events do not meaningfully contribute to daily noise complaint volumes in New York City, challenging the initial hypothesis that city-sanctioned events would be a major source of noise-related complaints. Instead, noise complaints are primarily driven by fundamental temporal rhythms—weekend versus weekday patterns, seasonal cycles, and long-term trends—rather than discrete event occurrences.

The dominance of temporal patterns suggests that noise complaints reflect broader urban behavioral patterns rather than specific event-driven disruptions. The strong weekend effect indicates that residents are more sensitive to noise during leisure periods, possibly due to different expectations about quiet hours. Seasonal variations, particularly the summer peak, likely reflect both increased outdoor activities and the practical reality that open windows during warm weather expose residents to more ambient noise.

From a policy perspective, these findings suggest that noise management strategies should focus on addressing baseline temporal patterns rather than restricting permitted events. Enhanced noise mitigation during weekends and summer months, or targeted outreach in high-complaint ZIP codes, may be more effective than event-specific regulations. The weak correlation between events and complaints also implies that current event permitting processes are not creating significant noise problems, supporting the maintenance or expansion of public event programming as a valuable component of urban cultural life.

However, several limitations should be acknowledged. Daily-level aggregation may obscure hour-level effects where events could have immediate but short-lived impacts. Additionally, we analyzed all event types together; certain high-impact event categories might show different relationships if examined separately. Future work incorporating event type, duration, and scale could provide more nuanced insights.

## Future Work

A potential next step is to improve how we align events with complaints. Right now, we only match them by day, but matching at the **hour level** would help us see whether noise spikes happen during the actual period of an event. This finer alignment could reveal effects that are currently obscured.

Another useful extension is to break down events by **type, duration, and scale**. A film shoot, a farmers market, and a marathon race probably have different noise impacts. Adding information such as street closures or estimated attendance would help us understand which kinds of events matter most.

Additionally, adding **contextual variables**, like temperature, rainfall, holidays, or major city celebrations, would also help explain daily noise fluctuations. These factors could be included as control variables in the models to isolate the effect of events more clearly.

Finally, the dashboard could include more **predictive features**. Right now, we only implemented a basic linear regression model. More advanced models, such as random forests or gradient boosting, could be explored to improve prediction accuracy. Besides predicting the number of complaints in some date, we could also predict the likelihood of noise spikes occurring on different times and locations based on upcoming events.

## References

[1] Ramphal, S. et al. (2021). *Noise complaint patterns in New York City from January 2010 through February 2021*. International Journal of Environmental Research and Public Health, 18(4), 1–17. Available at: https://pmc.ncbi.nlm.nih.gov/articles/PMC8838876/

[2] Chen, Y., et al. (2025). *A Multi-Scale Spatiotemporal Analysis in New York City: Integrating Noise Complaint Rates and Urban Morphology*. Land, 14(3), 476. Available at: https://www.mdpi.com/2073-445X/14/3/476

[3] Zheng, Y., Liu, T., Wang, Y., Zhu, Y., Liu, Y., & Chang, E. (2014). *Diagnosing New York City’s Noises with Ubiquitous Data*. Microsoft Research Technical Report. Available at: https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/Diagnosing20NYC27s20noise20using20ubiquitious20data-yu.pdf

[4] NYC Open Data. *311 Noise Complaint Dataset*. New York City 311 Service Requests. Available at: https://data.cityofnewyork.us/Social-Services/311-Noise-Complaints/p5f6-bkga/about_data

[5] NYC Open Data. *NYC Permitted Event Information – Historical*. Office of Citywide Event Coordination and Management (CECM). Available at: https://data.cityofnewyork.us/City-Government/NYC-Permitted-Event-Information-Historical/bkfu-528j/about_data

