"""
A first attempt at an LSTM-based forecasting model.
"""

from typing import Literal, Optional, Sequence
from common.model import ForecastingModel
import pandas as pd
import torch
import torch.nn as nn

class NaiveLSTM(ForecastingModel):
    ModelInputData = list[float] # load at t-1, load at t-2, load at t-3, load at t-4, load at t-24, day of week, hour of day
    def __init__(self):
        self.device ="cpu"# torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        print(f"Using {self.device} device")

        # HACK: helper class: the lstm layer outputs a 1-length tuple of a tensor, we need to extract the tensor to pass it to the linear layer
        class LSTMWrapper(nn.Module):
            def __init__(self, lstm_layer):
                super().__init__()
                self.lstm_layer = lstm_layer
            
            def forward(self, input):
                output, _ = self.lstm_layer(input)
                return output

        # create a simple LSTM model
        # inputs: load at t-1, load at t-2, load at t-3, load at t-4, load at t-24, day of week, hour of day
        # outputs: load at t
        model = nn.Sequential(
            LSTMWrapper(nn.LSTM(input_size=7, hidden_size=16, num_layers=2, batch_first=True)),
            nn.Linear(16, 1)
        )
        self.model = model.to(self.device)
    
    def save_model(self, path: Optional[str] = None) -> None:
        if path is None:
            path = "models/naive_lstm.pth"
        torch.save(self.model.state_dict(), path)

    @staticmethod
    def load_model(path: Optional[str] = None) -> "NaiveLSTM":
        if path is None:
            path = "models/naive_lstm.pth"
        model = NaiveLSTM()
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
            target = df["load_mwh"].iloc[i]
            data.append((input_data, target))
        
        return data
    
    def train(self, train_data: Sequence[tuple[ModelInputData, float]], num_epochs: int = 1000, output_path: Optional[str] = None) -> None:
        X_train, y_train = zip(*train_data)
        X_train = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1)
        try:
            for epoch in range(num_epochs):
                self.model.train()
                optimizer.zero_grad()
                outputs = self.model(input=X_train)
                loss = criterion(outputs, y_train)
                loss.backward()
                optimizer.step()
                print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
        except KeyboardInterrupt:
            print("Training interrupted, saving model...")
        finally:
            self.save_model(output_path)

    def predict(self, test_data: Sequence[ModelInputData]) -> Sequence[float]:
        X_test = torch.tensor(test_data, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input=X_test)
        return outputs.squeeze(1).tolist()

model_class = NaiveLSTM