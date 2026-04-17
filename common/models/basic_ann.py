"""
A super-basic feedforward ANN model. Intended as a baseline.
"""

from typing import Literal, Literal, Optional, Sequence

import pandas as pd
import torch
import torch.nn as nn
from common.model import ForecastingModel

class BasicANN(ForecastingModel):
    ModelInputData = list[float] # load at t-1, load at t-2, load at t-3, load at t-4, load at t-24, day of week, hour of day
    def __init__(self):
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        print(f"Using {self.device} device")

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
        self.model = model.to(self.device)
    
    def save_model(self, path: Optional[str] = None) -> None:
        if path is None:
            path = "models/basic_ann.pth"
        torch.save(self.model.state_dict(), path)
    
    @staticmethod
    def load_model(path: Optional[str] = None) -> "BasicANN":
        if path is None:
            path = "models/basic_ann.pth"
        model = BasicANN()
        model.model.load_state_dict(torch.load(path))
        return model
    
    def load_dataset(self, name: Literal['train', 'test', 'val', 'all']) -> list[tuple[ModelInputData, float]]:
        match name:
            case "train":
                df = pd.read_csv("data/processed/train.csv")
            case "test":
                df = pd.read_csv("data/processed/test.csv")
            case "val":
                df = pd.read_csv("data/processed/val.csv")
            case "all":
                df = pd.read_csv("data/processed/iso_ne_load.csv")
        
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
        data = []

        for i in range(168, len(df)):
            input_data = [
                df["load_mwh"].iloc[i-1],
                df["load_mwh"].iloc[i-2],
                df["load_mwh"].iloc[i-3],
                df["load_mwh"].iloc[i-4],
                df["load_mwh"].iloc[i-24],
                df.index[i].dayofweek,
                df.index[i].hour
            ]
            output_data = df["load_mwh"].iloc[i]
            data.append((input_data, output_data))
        return data
    
    def train(self, train_data: Sequence[tuple[ModelInputData, float]], num_epochs: int, output_path: Optional[str] = None) -> None:
        """
        Train the model on the given training data, and save the resulting model to disk.
        train_data is intended to be the output of load_dataset('train').
        """
        X_train, y_train = zip(*train_data)
        X_train = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        for epoch in range(num_epochs):
            self.model.train()
            optimizer.zero_grad()
            outputs = self.model(X_train)
            loss = criterion(outputs, y_train)
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
        
        self.save_model(output_path)

    def predict(self, test_data: Sequence[ModelInputData]) -> list[float]:
        """
        Predict the load for the given test data.
        """
        X_test = torch.tensor(test_data, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_test).squeeze().cpu().numpy()
        return predictions.tolist()

model_class = BasicANN