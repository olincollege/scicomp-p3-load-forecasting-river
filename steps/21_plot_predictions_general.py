"""
Plot the predictions of a chosen model on the test set.
"""

import os
import importlib
import matplotlib.pyplot as plt
import pandas as pd

def main():
    models_dir = "common/models"
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".py") and f != "__init__.py"]
    model_choice = input(f"Choose a model to test from the following options: {', '.join(model_files)}\n")
    if model_choice not in model_files:
        print(f"Invalid choice: {model_choice}. Please choose a valid model file from the list.")
        return
    model_name = model_choice[:-3]  # remove .py extension
    module = importlib.import_module(f"common.models.{model_name}")
    model_class = module.model_class  # every model file should define a variable model_class that points to the model class defined in that file

    weight_files = [f for f in os.listdir("models") if f.startswith(model_name) and f.endswith(".pth")]
    print(f"Found the following weight files for {model_name}: {', '.join(weight_files)}")
    file_choice = input(f"Choose a file to load the model from (press Enter to use default path): ")
    if file_choice and file_choice not in weight_files:
        print(f"Invalid choice: {file_choice}. Please choose a valid weight file from the list.")
        return
    model = model_class.load_model(os.path.join("models", file_choice) if file_choice else None)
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
    plt.figure(figsize=(12, 6))
    plt.plot(test_df.index, test_df["load_mwh"], label="True Values")
    plt.plot(prediction_dates, predictions, label="Predictions")
    plt.xlabel("Datetime")
    plt.ylabel("Load (MWh)")
    plt.title(f"Predictions vs True Values for {model.__class__.__name__}")
    plt.legend()
    plt.show()

