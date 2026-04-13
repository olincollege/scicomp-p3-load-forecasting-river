## Project goal
Create a short-term electricity load forecasting model, and compare it to the model discussed in "[Deep Learning-Based Short-Term Load Forecasting for Supporting Demand Response Program in Hybrid Energy System](https://doi.org/10.3390/en12173359)" by Pramono et al. (2019)

## Download data
Unzip the `data/raw.zip` file into `data/raw/` to get the raw data. If you want to get the data from scratch, then run step 0 to scrape the past 7 years of data from the [ISO New England website](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys). This step is fragile and will take ~30 minutes.

If I end up using temperature data, it'll probably be from [here](https://www.ncei.noaa.gov/access/search/data-search/global-hourly).