## Project goal
This project seeks to create a short-term electricity load forecasting model, and compare it to the model discussed in "[Deep Learning-Based Short-Term Load Forecasting for Supporting Demand Response Program in Hybrid Energy System](https://doi.org/10.3390/en12173359)" by Pramono et al. (2019).

![A line chart showing actual and predicted load over time. The predicted load closely follows the actual load, with some deviations.](images/onedaycnn_narrow.png)

## Models trained
Eight models were trained and evaluated on a dataset of electricity load from New England's Independent System Operator (ISO-NE). Models varied in topology, input data, and training time.

### ANN family
Five models were trained as variants of a basic feedforward artificial neural network (ANN) with one hidden layer of 16 neurons. The basic model was provided with inputs of the electricity load from the past 4 hours, as well as the load from the same hour on the previous day, and the current hour of the day and the day of the week. This model was evaluated at three levels of training: insufficient training (1000 epochs), standard training (15000 epochs), and extra training (100000 epochs).

Two additional ANNs were trained with the same architecture, but with different inputs. One model was trained with only the past 24 hours of load data as input, while the other model was trained with both the past 24 hours of load data and the time features (hour of day and day of week).

### LSTM family
Two models were trained using long short-term memory (LSTM) topology. Both models used a 2-layer LSTM with a hidden size of 16, followed by a linear layer to produce the output. The first model ("Naive LSTM") was given the same inputs as the basic ANN model (load at t-1, load at t-2, load at t-3, load at t-4, load at t-24, day of week, hour of day). It was then realized that the non-sequential input data was not well-suited for the LSTM architecture, so a second model was trained with only the past 24 hours of load data as input.

### CNN 
A convolutional neural network (CNN) was trained that took the past 24 hours of load data as input to two 1D convolutional layers followed by a linear layer to produce the output.

## Results
The models above were compared to the benchmarks reported to the paper. Metrics used were root mean square error (RMSE), mean absolute error (MAE), and mean absolute percentage error (MAPE). The results are summarized in the table below:

| Model | RMSE (MWh) | MAE (MWh) | MAPE (%) |
| --- | --- | --- | --- |
| Benchmark 1 (Pramono et al., 2019) | 85.1 | 59.0 | 0.4000 |
| Benchmark 2 (Pramono et al., 2019) | 85.3 | 62.2 | 0.4600 |
| Basic ANN (insufficient training) | 666.3 | 518.3 | 0.0390 |
| Basic ANN | 337.6 | 252.7 | 0.0191 |
| Basic ANN (extra training) | 307.1 | 226.1 | 0.0171 |
| Naive LSTM | 2439.6 | 1969.9 | 0.1471 |
| LSTM (24h input) | 2522.0 | 2015.3 | 0.1490 |
| CNN | 264.1 | 197.8 | 0.0151 |
| ANN (only 24h input) | 276.7 | 206.7 | 0.0158 |
| ANN (time + 24h input) | 277.0 | 206.5 | 0.0157 |

The best results were achieved by the CNN model, which significantly outperformed the benchmarks in MAPE and, while not exceeding the benchmark RMSE and MAE, was best mof my models. The ANN models also performed well, with the time + 24h input model slightly outperforming the rest. The LSTM models performed very poorly. This is almost certainly due to a fundamental misunderstanding of how LSTMs work.

## Strengths and Weaknesses

## Usage
### Prerequisite: Download data
Unzip the `data/raw.zip` file into `data/raw/` to get the raw data. If you want to get the data from scratch, then run step 0 to scrape the past 7 years of data from the [ISO New England website](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys). This step is fragile and will take ~30 minutes.


### (with `uv`)
[`uv`](https://docs.astral.sh/uv/) is an incredible Python package manager. If you have it installed, simply run `uv run python main.py` and the program will launch with all dependencies being automatically installed.

### (without `uv`)
If you don't have `uv` installed and don't want to use it:

0. Make sure you have at least Python 3.13.
1. Set up a venv to install dependencies into.
2. `pip install -r requirements.txt`
3. `python main.py`

Once you have the program running, you will be provided a list of steps to run. See below for what each step does.

You will often be offered a choice of classifiers or datasets. The various options for these are discussed below.

## Steps




