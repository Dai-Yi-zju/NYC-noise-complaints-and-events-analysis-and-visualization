# Final Project Report

**Video URL**: [Project Video](https://drive.google.com/file/d/1tf6TNVhkAgoKQYfNbBaHLvKi84L9ovGG/view?usp=sharing)

## Abstract 
This project investigates the spatiotemporal distribution of urban noise complaints and the potential relationships between permitted events and noise complaints using New York City (NYC) 311 noise complaints data and permitted events data. As we know, noise pollution is a significant issue in the governance of cities, and NYC's rich, long-term noise complaints data and extensive records of permitted events provide a strong foundation for us to investigate the relationship between the two.

We first cleaned, standardized, and geolocated the two types of data quantitatively, and then constructed multidimensional features including time, space, and event categories. After that, we used aggregation analysis, hotspot mapping, micro-scale grid matching, Pearson correlation, OLS linear regression, and SHAP interpretability analysis to assess the relationship between events and noise complaints. 

The results show that noise complaints are mainly driven by temporal cycles, especially weekday VS weekend behavior, monthly seasonality, and other long-term trends. However, for permitted events, despite initial expectations, permitted city events show a weak correlation with noise complaints. Maybe some local clusters exist, but no systematic city-wide effect was found. Furthermore, noise prediction models show that daily noise levels can be effectively predicted using only temporal cycles. 

Finally, we constructed an interactive dashboard using Streamlit to help users explore noise complaints and event patterns from multiple dimensions. This project also revealed that noise management policies could benefit more from understanding behavioral rhythms rather than focusing only on urban events.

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

To address research question 1, we analyzed noise complaint distributions across different temporal dimensions. The results from last year are shown in Figures 1a and 1b. Hourly analysis reveals clear peaks during evening and nighttime hours. This pattern reflects the increased sensitivity of urban residents to noise during rest periods. Weekday versus weekend analysis demonstrates that weekends consistently generate more complaints than weekdays, as the aggregation of Saturdays and Sundays accounts for 40 percent of the pie chart, and day-of-week patterns also show peaking on weekends. Monthly trends exhibit strong seasonal variation, with summer and Autumn months showing the highest complaint volumes, likely due to increased outdoor activities.

![Temporal Distribution Part 1](../img/final_report/p2_1.png)

*Figure 1a: Hourly trend and weekday/weekend comparison of noise complaints.*

![Temporal Distribution Part 2](../img/final_report/p2_2.png)

*Figure 1b: Day-of-week pattern and monthly seasonal trends of noise complaints.*

### Spatial Distribution Patterns

Addressing research question 2, spatial analysis reveals a significant geographic concentration of noise complaints. We conducted an interactive map to show hotspots across NYC. Borough-level analysis shows uneven distribution across the five boroughs, with Bronx, Brooklyn, and Manhattan experiencing higher complaint rates. The top 10 ZIP codes by complaint volume highlight persistent hotspots, while street-level aggregation identifies specific corridors where noise complaints cluster.

![Spatial Distribution](../img/final_report/p1.png)

*Figure 2: Spatial distribution of noise complaints showing borough shares and most reported ZIP codes.*

### Event Patterns

To answer research question 3, we analyzed how NYC permitted events vary by time, type, and borough. Figure 3a and 3b show events between 2012 and 2025 in all boroughs. The top event types include Farmers Market, Block Party, Sidewalk Sale, and various cultural activities. Events cluster on weekends and during the 8-10 AM peak, with certain event types occurring more frequently during specific seasons. The monthly event trend shows temporal patterns that partially overlap with noise complaint patterns, yet the relationship requires further statistical investigation.

![Event Patterns Part 1](../img/final_report/p3_1.png)

*Figure 3a: Top event types and events by start hour.*

![Event Patterns Part 2](../img/final_report/p3_2.png)

*Figure 3b: Events by day of week and monthly event trend over time.*

### Event-Noise Relationship

To investigate research question 4, we examined the relationship between permitted events and noise complaints. The correlation heatmap shows a relatively low correlation between these two parameters. Then, we conducted OLS regression and SHAP value analysis. OLS regression analysis on daily-level data shows that event frequency has a statistically insignificant coefficient (p > 0.05), while weekend effects and seasonal patterns dominate variation in daily noise complaints. It indicates that human activity patterns strongly drive daily noise complaint volumes. SHAP value analysis(Figure 4) confirms the same conclusion, as temporal features contribute much more to model predictions than event counts.  With the positive and significant year coefficient, we also found that noise complaints have been rising steadily over time.

![Factor Analysis](../img/final_report/p4.png)

*Figure 4: SHAP values showing weak association between events and noise complaints.*

To verify our assumption that  **`event_count` had almost no effect** on daily noise complaints, we further  aggregated noise complaints and events into small **latitude/longitude grid cells**  to check whether locations with more events also tend to have more noise, as shown in figure 5. The result reveals very weak correlations between event density and noise complaint density at the grid-cell level. Visual inspection of spatial maps and scatter plots shows that high-noise areas often occur independently of event locations. This suggests that permitted events are not a major driver of noise complaints, even at fine spatial scales.

![Noise-Event Spatial Relationship](../img/final_report/p5.png)

*Figure 5: Spatial map showing weak correlation between event density and noise complaint density at grid-cell level.*

### Prediction Model Performance

Our log-linear prediction model demonstrates that temporal patterns alone can effectively forecast daily noise complaint levels. The baseline model, using only seasonal features, weekday effects, and long-term trends, achieves R² ≈ 0.65. An improved model incorporating lag features (previous day, same day last week) and moving averages (7-day and 30-day) shows enhanced accuracy (R² ≈ 0.75), with reduced mean absolute error and root mean squared error. Prediction intervals capture most of the variation in daily noise complaints, and the forecast visualization demonstrates that cyclical temporal characteristics explain noise fluctuations well without requiring event variables (Figure 6).

![Noise Predictor](../img/final_report/p6.png)

*Figure 6: Model performance comparison, actual vs predicted values, and 30-day forecast showing effective prediction using temporal patterns alone.*

## Discussion
From this project, we conclude one valuable takeaway: **The patterns of noise complaints in New York City are shaped far more by underlying temporal rhythms than by the occurrence of permitted public events.** Although at first thought, we intuitively expect public events to meaningfully increase local noise levels, our analyses consistently show weak associations at both daily and local scales. Instead, temporal factors such as weekend effects and seasonal cycles remain the dominant drivers of the noise complaints. These results indicate that noise complaints mostly reflect collective urban behaviors rather than isolated disruptions from scheduled events.

We design a system to integrate different urban datasets and analyze them as a whole. This helps to better investigate the relationships between different data sources and explore potential patterns. Our dashboards combined temporal analysis, spatial analysis, and fine-grained grid matching, providing an innovative method to explore whether public events affect noise complaints. What’s more, it also provides  straightforward and clear visualizations of where and when noise issues are most prominent. The user can quickly identify recurring hotspots and explore their neighborhood with immediate feedback. 

Our project has its own practical value. For the individuals, they can utilize the Streamlit dashboard to explore the temporal and spatial distribution of noise in New York City.  It could be quite helpful for decision-making in house renting. City administrators can also gain some inspiration for urban governance, with the assistance of a noise predictor to forecast noise complaints. As the takeaway implies, compared to imposing additional restrictions on public events, the noise mitigation strategies may be more effective if they focus on predictable, recurring patterns. Such findings offer useful foundations for understanding how urban activity shapes residents’ noise experiences.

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

