"""
Split the processed dataset into training, test, and validation sets, and save them to disk for later use.
"""

import pandas as pd

def main():
    try:
        df = pd.read_csv("data/processed/iso_ne_load.csv")
    except FileNotFoundError:
        print("Processed data file not found. Please run step 1 to parse the ISO-NE data.")
        return

    df["datetime"] = pd.to_datetime(df["datetime"])
    df.set_index("datetime", inplace=True)

    # split the data into training (first 80%), validation (next 10%), and test (last 10%) sets
    train_size = int(len(df) * 0.8)
    val_size = int(len(df) * 0.1)
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size + val_size]
    test_df = df.iloc[train_size + val_size:]

    print(f"Training set: {len(train_df)} data points")
    print(f"Validation set: {len(val_df)} data points")
    print(f"Test set: {len(test_df)} data points")

    train_df.to_csv("data/processed/train.csv")
    val_df.to_csv("data/processed/val.csv")
    test_df.to_csv("data/processed/test.csv")