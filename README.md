## Problem and project goal
When planning how to utilize electricity resources (like power plants, batteries, and transmission lines), it is useful to have a prediction for what the demand will be for electricity over the next few hours. This is called short-term load forecasting. This project seeks to create a short-term load forecasting model for the ISO New England region, and compare it to the model discussed in "[Deep Learning-Based Short-Term Load Forecasting for Supporting Demand Response Program in Hybrid Energy System](https://doi.org/10.3390/en12173359)" by Pramono et al. (2019).

![A line chart showing actual and predicted load over time. The predicted load closely follows the actual load, with some deviations.](images/onedaycnn_narrow.png)
Above are the results of one of the models trained in this project (the CNN model) compared to the actual load data for several days. The predicted load closely follows the actual load, with some deviations. This is a good example of the performance of the models trained in this project.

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
The models above were compared to the benchmarks reported to the paper. Metrics used were root mean square error (RMSE), mean absolute error (MAE), and mean absolute percentage error (MAPE). Lower is better for all three metrics. The results are summarized in the table below:

| Model | RMSE (MWh) | MAE (MWh) | MAPE (%) |
| --- | --- | --- | --- |
| Basic ANN (insufficient training) | 749.8 | 570.5 | 4.37 |
| Basic ANN | 325.6 | 244.4 | 1.89 |
| Basic ANN (extra training) | 291.3 | 215.8 | 1.68 |
| ANN (only 24h input) | 265.2 | 199.2 | 1.56 |
| ANN (time + 24h input) | 266.2 | 199.4 | 1.55 |
| Naive LSTM | 2729.7 | 2133.2 | 16.53 |
| LSTM (24h input) | 2522.0 | 2015.3 | 14.90 |
| CNN | 254.1 | 190.3 | 1.49 |
| Benchmark 1 (Pramono et al., 2019) | 85.1 | 59.0 | 0.40 |
| Benchmark 2 (Pramono et al., 2019) | 85.3 | 62.2 | 0.46|

The best results were achieved by the CNN model, which, while not exceeding the benchmark metrics, was best among my models in all metrics. The properly-trained ANN models also performed well, with the time + 24h input model slightly outperforming the rest. The LSTM models performed very poorly. This is almost certainly due to a fundamental misconfiguration in the training or setup of these models. Ultimately, the CNN model would be recommended for use in a real-world application, as it is the best-performing model produced.

## Strengths and Weaknesses
This project ultimately provides a few reasonably functional short-term load forecasters that are competitive with the benchmarks provided in the paper. While not nearly as accurate as other available models, they are very simple models that are very fast to train, and the interface is relatively user-friendly. It would be reasonable to use this forecaster e.g. to make decisions about when to charge or discharge a non-critical battery system in order to minimize electricity costs. However, this forecaster has not been validated stringently enough to be trusted for critical applications. Additionally, it should not be used for forecasting in other regions without retraining on local data, as the models are likely to have learned patterns specific to the ISO-NE region.

## Testing and correctness
The testing philosophy for this project is that as long as the metric calculations are shown to be correct, the correctness of a given model is shown by its performance on the metrics. To that end, Pytest unit tests verify the RMSE, MAE, and MAPE calculations in `model.py`. Additionally, model correctness is validated qualitatively by visual inspection of the results with Step 11. Some additional Pytest unit tests exist that mostly make sure that steps run without errors, but these are more for convenience and regression testing than for verifying correctness.

## Usage
### Prerequisite: Download data
Unzip the `data/raw.zip` file into `data/raw/` to get the raw data (note: make sure you don't accidentally put the data in `data/` or `data/raw/raw/`). If you want to get the data from scratch, then run step 0 to scrape the past 7 years of data from the [ISO New England website](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys). This step is fragile and will take ~30 minutes.


### (with `uv`)
[`uv`](https://docs.astral.sh/uv/) is an incredible Python package manager. If you have it installed, simply run `uv run python main.py` and the program will launch with all dependencies being automatically installed.

### (without `uv`)
If you don't have `uv` installed and don't want to use it:

0. Make sure you have at least Python 3.13.
1. Set up a venv to install dependencies into.
2. `pip install -r requirements.txt`
3. `python main.py`

Once you have the program running, you will be provided a list of steps to run. See below for what each step does.

### Troubleshooting: run on the CPU
This project is intended to be run on an Nvidia GPU. If your machine does not have one, or if you are having trouble running on your GPU, you can force the usage of the CPU by opening `pyproject.toml`, removing the `-cu128` from lines 18 and 27, and replacing `cu128` with `cpu` on line 19, then running `uv sync` to update the dependencies. This will make the program run on the CPU, which should work on any machine, albeit more slowly. This project has been tested on GPU and CPU on two separate Windows and Linux machines, so it _should_ work anywhere. However, if you're still having trouble, then please seek me out. I don't want CUDA setup to be the reason that you can't run the project.

## Steps
This project is split into several steps that can be run independently. This was done to make it easier to iterate on individual subsections of the project without having to run the entire pipeline every time. The steps are roughly in the order they are intended to be run and are categorized into data processing steps (steps 0-3), model training and eval (steps 10-12), and cross-comparison and plotting (steps 20-21). 

### Step 00: Download data
This step scrapes the past 7 years of hourly load data from the ISO New England website. This is a fragile step that may break if the website changes its structure, and it takes about 30 minutes to run. It is not recommended or necessary to run this step, as the data is already provided in the `data/raw.zip` file. However, it is included as a reference for how the data was obtained.

### Step 01: Preprocess data
This step takes the raw data from ISO-NE and translates it into a single CSV that includes only the timestamp and the load. 
Run this once, to generate the `data/processed/iso_ne_load.csv` file. After that, you can skip this step and use the processed CSV directly.

Depends on either step 00 or the extraction of the `data/raw.zip` file.

### Step 02: Split data
This step splits the processed data into training, test, and validation sets with an 80-10-10 split. The training set is used to train the models, the test set is used to evaluate the models during development, and the validation set is used to evaluate the final performance of the models.
Run this once, to generate the `data/processed/train.csv`, `data/processed/test.csv`, and `data/processed/val.csv` files. After that, you can skip this step and use the split CSV files directly.

Depends on step 01.

### Step 03: Plot actual load data
This step generates a line plot of the actual load data over time. This is useful for visualizing the raw data and making sure that it has been downloaded correctly. It should look something like this:
![A line chart showing the actual load over time. The load fluctuates throughout the day and across different days, with some seasonal patterns visible.](images/raw_data.png)
Running this step is optional.

Depends on step 01.

### Step 10: Train model
This step trains a model on the training data. You will be prompted to select which model you want to train, and the model will be trained for a specified number of epochs. The trained model will be saved to disk for later evaluation. The models are all very small, so training should take a few minutes at most. 10,000 epochs is usually a good place to start. If the loss is still decreasing at that point, you can try training for more epochs to see if the performance improves.
Run this step once for each model you want to use, or use the pre-trained models distributed with the project in the `models/` directory.

Depends on step 02.

### Step 11: Plot model predictions
This step generates a comparison line plot of the actual load vs the predicted load for the test data, as well as computing the RMSE, MAE, and MAPE metrics for the model. This is useful for visualizing how well the model is performing and identifying any patterns in the errors. You can zoom into specific regions with the magnifying glass tool in the bottom toolbar. It should look something like this:
![](images/step11-results.png)

Depends on step 10, or use the pre-trained models.

### Step 12: Live data predict
This step walks the user through downloading the latest data from ISO-NE and runs a model on it to make a comparison for what the load should be for this hour. It should look something like this:
![](images/prediction.png)

Depends on step 10, or use the pre-trained models.

### Step 20: Compare models
This step computes the error metrics (RMSE, MAE, MAPE) for all the models on the verification set and compares them to the results from the paper. This is useful for evaluating the performance of the models and seeing how they stack up against the benchmarks. Results should be a table very similar to the one shown in the Results section above.

Depends on step 10, or use the pre-trained models.

### Step 21: Interpret ANN
This step tries to explain what features in the input data a given model relies on most. It only works for the ANN family of models (not the LSTMs or the CNN). It is somewhat separate from the rest of the pipeline, and outputs its charts to `data/interpretability`. This is useful for understanding how the model is making its predictions.

Depends on step 10, or use the pre-trained ANN models.
