"""
Load the predictions from the ANN model and plot them against the true values for the test set.
"""

from common.models.naive_lstm import NaiveLSTM
import matplotlib.pyplot as plt
import pandas as pd

def main():
    # load the test data
    model = NaiveLSTM.load_model()
    test_data = model.load_dataset("test")
    predictions, rmse, mae, mape = model.predict_and_get_metrics(test_data)

    print(f"LSTM metrics on test set: RMSE={rmse:.4f}, MAE={mae:.4f}, MAPE={mape:.4f}%")

    # correlate the predictions with their dates
    test_df = pd.read_csv("data/processed/test.csv")
    test_df["datetime"] = pd.to_datetime(test_df["datetime"])
    test_df.set_index("datetime", inplace=True)
    # predictions will not be as long as the test set because we need to drop the first several rows to get the lag features
    prediction_dates = test_df.index[len(test_df) - len(predictions):]

    # plot the true values and the predictions
    fig = plt.figure()
    plt.plot(test_df.index, test_df["load_mwh"], label="True Values")
    plt.plot(prediction_dates, predictions, label="LSTM Predictions")
    fig.autofmt_xdate()
    plt.xlabel("Datetime")
    plt.ylabel("Load (MWh)")
    plt.title("LSTM Predictions vs True Values")
    plt.legend()
    plt.show()