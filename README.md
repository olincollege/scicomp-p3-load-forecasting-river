## Project goal
Create a short-term electricity load forecasting model, and compare it to the model discussed in "[Deep Learning-Based Short-Term Load Forecasting for Supporting Demand Response Program in Hybrid Energy System](https://doi.org/10.3390/en12173359)" by Pramono et al. (2019)

## Download data
Go to [ISO-NE's Request Additional Data](https://www.iso-ne.com/participate/support/request-information) page and fill out the form, asking for historical hourly system demand data.

If that doesn't work, go to [ISO-NE's Hourly Real-Time System Demand](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys) and download several packs of 2-week historical data. Dump the csv files into `data/raw/`.

If I end up using temperature data, it'll probably be from [here](https://www.ncei.noaa.gov/access/search/data-search/global-hourly).