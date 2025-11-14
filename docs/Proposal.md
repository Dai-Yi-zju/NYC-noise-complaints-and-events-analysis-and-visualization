# Final Project Proposal

**Requirements**

A short summary (3-4 paragraphs, about one page) of the data science problem you are addressing and what your solution will address. Feel free to include a figure or sketch to illustrate your project.

Each group should submit the URL pointing to this document on your github repo.

**GitHub Repo URL**

https://github.com/CMU-IDS-Fall-2025/final-project-f25-team666/blob/main/Proposal.md

**Group Members**

Junjie Huang, Yuteng Zhang, Yi Dai and Yuhang Zeng

## Step 1: Project Proposal

**Problem description**

In this project, we want to explore the patterns of NYC noise complaints and the relationship between them and city events. The specific probelms to be addressed include: 

1. What's the distribution of noise complaints within a day?
2. What's the distribution of noise complaints across time (weekends/weekdays)?
3. What's the distribution of noise complaints across months?
4. Are there high-noise communities or streets?
5. Do city events, for example film, affect the number of noise complaints?
6. Which kinds of city events affect noise complaints most?


**Main Datasets**

We will use two datasets: ([NYC 311 Service Requests](https://data.cityofnewyork.us/Social-Services/311-Noise-Complaints/p5f6-bkga/about_data)) as the main dataset and 
([NYC Permitted Event Information - Historical](https://data.cityofnewyork.us/City-Government/NYC-Permitted-Event-Information-Historical/bkfu-528j/about_data)) as the augmented dataset. The main dataset contains 7.83M rows and 39 columns, including the complaint type, incident address, street and time. It can be used to answer problems 1-4. The augmented dataset contains 31.8M rows and 12 columns, including event name, time, event type and location information. The two datasets combined can be used to answer problems 5-6.

**Proposed Solution**

Firstly, we will clean and preprocess [NYC 311 Service Requests (Noise Complaints)](https://data.cityofnewyork.us/Social-Services/311-Noise-Complaints/p5f6-bkga/about_data): filtering and extracting some relevant columns, like complaint types, timestamps, complaint locations,latitude, longtitude and so on. Then we will implement exploratory data analysis to visualize temporal and spatial distributions, such as hourly distributions of noise complaints, weekday-weekend difference of the frequency of noise complaints and location cluster of noise complaints. Meanwhile, As for [NYC Permitted Event Information - Historical](https://data.cityofnewyork.us/City-Government/NYC-Permitted-Event-Information-Historical/bkfu-528j/about_data), we will filter and extract event type, start and end dates, and event location. Then, through comparing the distance and time window of city events and noise complaints, we can identify overlapping cases of city events and noise complaints. Moreover, we can also explore spatial noise and events hotspots across neighborhoods through dynamic heatmaps and trend plots.

To extend our analysis, we will implement machine learning and statistical models to explore deeper data patterns. Clustering models, like K-Means, will be used to identify high-noise-complaint and high-event-frequency communities and latent relationships between events and noise complaints. And we can use PCA or UMAP for dimensionality reduction to help visualize similarities of noise  complaints among different communities and time. Finally, we can build a Streamlit dashboard and a written report. In the dashboard and report, We expect to illustrate temporal and spatial distribution patterns of NYC noise complaints, quantify the effect of permitted events on complaint frequency, reveal community and time level differencts in noise complaints through clustering and dimensionality reduction and accordingly provide meaningful insights for city planners and nearby residents on managing urban sound environments and assigning city events reasonably.


## Step 2: Sketches and Data Analysis

**Data Processing**

Our datasets [NYC 311 Noise Complaints](https://data.cityofnewyork.us/Social-Services/311-Noise-Complaints/p5f6-bkga/about_data)(noise dataset) and  [NYC Permitted Event Information - Historical](https://data.cityofnewyork.us/City-Government/NYC-Permitted-Event-Information-Historical/bkfu-528j/about_data)(event dataset) have large file sizes. The total file size is around 20 GB. We will need to do substantial data cleanup.

First, the noise dataset contains 7.86 million rows and 39 columns. We will keeps important columns such `Complaint Type`, `Created Date`, `Incident Zip`, `Street Name`, `Latitude`, and `Longitude`. And we will drop unnecessary columns such as `Agency`, `Resolution Description`, and some columns that provide repeated information. Then, we will drop the `na` values in the important rows. Finally, we will save the cleaned data to `.parquet` file for later use.

Second, the event dataset contains 32.0 million rows and 12 columns. Similarly, we will drop irrelevant columns `Community Board` and `Police Precinct`. The rows with missing values will be dropped. Also, to make the event dataset consistent with the noise dataset, we will filter events: `Start Date/Time` > min value of start time of the noise dataset, and `End Date/Time` < max value of end time of the noise dataset.

Below are some screenshots of explored data:

<!-- ![dataframe](img/noise%20and%20event%20dataframe.png)
![simple noise visual](img/example%20visualization%20of%20noise.png)
![simple event visual](img/example%20visualization%20of%20event.png) -->

The Dataframe of noise and event data:

<img src="../img/noise%20and%20event%20dataframe.png" width="40%">


Some simple visualizaions of noise dataset:

<img src="../img/example%20visualization%20of%20noise.png" width="40%">
  

Some simple visualizaions of event dataset:

<img src="../img/example%20visualization%20of%20event.png" width="40%">


**System Design**

#### 1.Temporal Distribution

#### 🕒 Temporal Distribution (Junjie Huang)

**Date and Hour Filters**  
Users can interactively select a date range and hour range. All visualizations dynamically update based on these filters.

![Time Filter](../img/temporal_distribution/time_filter.png)

**Hourly Trend (Area Chart)**  
A smooth area chart shows the volume of noise complaints across 24 hours.  
This highlights high-activity periods such as late-night peaks.

![Hourly Trend](../img/temporal_distribution/day_dist.png)

**Weekday vs Weekend (Donut Chart)**  
A donut chart compares the complaint proportions between weekdays and weekends.

![Weekday vs Weekend](../img/temporal_distribution/weekday_weekend.png)

**Day of Week Pattern (Bar Chart)**  
A bar chart shows complaint frequency across Monday to Sunday.

![Day of Week](../img/temporal_distribution/week_dist.png)

**Monthly Trend (Line Chart)**  
A line chart shows the monthly trend of noise complaints over the year.

![Monthly Trend](../img/temporal_distribution/month_dist.png)

---

#### 2.Spatial Distribution

#### 🗺️ Spatial Distribution (Yuhang Zeng)

**Date and Complaint Filters**  
Users can interactively select a date range and filter ZIP codes by the number of complaints. The map and all visualizations dynamically update based on these filters.

**ZIP Code Hotspot Map**  
An interactive map shows NYC 311 noise complaints aggregated by ZIP code. Each point represents a ZIP code centroid, with size indicating the volume of complaints. This helps identify high-noise communities across the city.

![ZIP Code Map](../img/spacial_distribution/map.png)

**Top ZIP Hot Spots (Bar Chart)**  
A horizontal bar chart displays the top 10 ZIP codes with the most noise complaints. This highlights the busiest neighborhoods for noise-related issues.

![Top ZIP Hot Spots](../img/spacial_distribution/top_zip_hot_spots.png)

**Borough Share (Donut Chart)**  
A donut chart compares the complaint proportions across different NYC boroughs, revealing which boroughs experience the most noise complaints.

![Borough Share](../img/spacial_distribution/borough_share.png)

**Most Reported Streets (Bar Chart)**  
A bar chart shows the top 10 streets with the highest number of noise complaints, helping identify specific high-noise streets within neighborhoods.

![Most Reported Streets](../img/spacial_distribution/most_reported_street.png)


---

#### 3.Event Analysis

#### Event Analysis (Yi Dai)

**Event Type Distribution and Start Time Pattern**
This distribution displays the top event types by frequency and examines event start hours. There are many permitted activities such as Farmers Market, Block Party and Sidewalk Sale. The strongest spike occurs around 8-10 AM and some smaller clusters appear around 6-7 AM and 11AM-12PM.

![Event Type Distribution and Start Time Pattern](../img/event/example_visualization_of_event.png)


---

## How to run the prototype

1. Create a fresh Python 3.10+ environment and install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Make sure the cleaned parquet files stay in the `data/` folder (it is already ignored by git).
3. From the repo root, start the Streamlit app:
   ```
   streamlit run src/home.py
   ```
4. Streamlit exposes the multi-page dashboard. Use the sidebar to open the temporal, spatial, or events sketches.
5. Stop the server with `Ctrl+C` when you finish.