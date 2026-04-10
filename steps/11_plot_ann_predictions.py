"""
Load the predictions from the ANN model and plot them against the true values for the test set.
"""

import pandas as pd
import matplotlib.pyplot as plt

def main():
    # load the test data
    test_df = pd.read_csv("data/processed/test.csv")
    test_df["datetime"] = pd.to_datetime(test_df["datetime"])
    test_df.set_index("datetime", inplace=True)

    # load the predictions from the ANN model
    ann_predictions = pd.read_csv("data/predictions/ann_predictions.csv", index_col=0, parse_dates=True)

    # plot the true values and the predictions
    plt.figure(figsize=(12, 6))
    plt.plot(test_df.index, test_df["load_mwh"], label="True Values")
    plt.plot(ann_predictions.index, ann_predictions["predicted_load_mwh"], label="ANN Predictions")
    plt.xlabel("Datetime")
    plt.ylabel("Load (MWh)")
    plt.title("ANN Predictions vs True Values")
    plt.legend()
    plt.show()