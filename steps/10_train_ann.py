"""
Train a simple ANN on the ISO-NE load data, and save the model to disk.
"""

import pandas as pd
import torch
import torch.nn as nn
import os


def main():
    # load the training data
    train_df = pd.read_csv("data/processed/train.csv")
    train_df["datetime"] = pd.to_datetime(train_df["datetime"])
    train_df.set_index("datetime", inplace=True)

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    # create a simple ANN model
    # inputs: load at t-1, load at t-2, load at t-3, load at t-4, load at t-24, day of week, hour of day
    # outputs: load at t
    model = nn.Sequential(
        nn.Linear(7, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    )
    # create the training data
    X_train = []
    y_train = []
    for i in range(168, len(train_df)):
        X_train.append([
            train_df["load_mwh"].iloc[i-1],
            train_df["load_mwh"].iloc[i-2],
            train_df["load_mwh"].iloc[i-3],
            train_df["load_mwh"].iloc[i-4],
            train_df["load_mwh"].iloc[i-24],
            train_df.index[i].dayofweek,
            train_df.index[i].hour
        ])
        y_train.append(train_df["load_mwh"].iloc[i])
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    # train the model
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.to(device)

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    num_epochs = 1000
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

    # run the model on the test data to make sure it works
    test_df = pd.read_csv("data/processed/test.csv")
    test_df["datetime"] = pd.to_datetime(test_df["datetime"])
    test_df.set_index("datetime", inplace=True)
    X_test = []
    for i in range(168, len(test_df)):
        X_test.append([
            test_df["load_mwh"].iloc[i-1],
            test_df["load_mwh"].iloc[i-2],
            test_df["load_mwh"].iloc[i-3],
            test_df["load_mwh"].iloc[i-4],
            test_df["load_mwh"].iloc[i-24],
            test_df.index[i].dayofweek,
            test_df.index[i].hour
        ])
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    prediction_datetimes = test_df.index[168:]
    model.eval()
    with torch.no_grad():
        predictions = model(X_test)

    print("Predictions on test data:")
    for i in range(5):
        print(f"Predicted load at {prediction_datetimes[i]}: {predictions[i].item():.2f} (actual: {test_df['load_mwh'].iloc[168+i]:.2f})")
    
    # save the predictions to a CSV file
    predictions_df = pd.DataFrame({
        "datetime": prediction_datetimes,
        "predicted_load_mwh": predictions.cpu().numpy().flatten()
    })
    os.makedirs("data/predictions", exist_ok=True)
    predictions_df.to_csv("data/predictions/ann_predictions.csv", index=False)

    # save the model to disk
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/ann_model.pth")