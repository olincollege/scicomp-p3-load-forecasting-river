"""
Plot the predictions of a chosen model on the test set.
"""

import matplotlib.pyplot as plt
from common import ui
import pandas as pd

def main():
    model = ui.get_preloaded_model_interactive()
    print(f"Loaded model: {model.__class__.__name__}")
    test_data = model.load_dataset("test")
    predictions, rmse, mae, mape = model.predict_and_get_metrics(test_data)
    print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.4f}")

    # correlate the predictions with their dates
    test_df = pd.read_csv("data/processed/test.csv")
    test_df["datetime"] = pd.to_datetime(test_df["datetime"])
    test_df.set_index("datetime", inplace=True)
    # predictions will not be as long as the test set because we need to drop the first several rows to get the lag features
    prediction_dates = test_df.index[len(test_df) - len(predictions):]

    # plot the true values and the predictions
    fig = plt.figure()
    plt.plot(test_df.index, test_df["load_mwh"], label="True Values")
    plt.plot(prediction_dates, predictions, label="Predictions")
    fig.autofmt_xdate() # make the x-axis labels more readable by rotating them and adjusting their alignment
    plt.xlabel("Datetime")
    plt.ylabel("Load (MWh)")
    plt.title(f"Predictions vs True Values for {model.__class__.__name__}")
    plt.legend()
    plt.show()

