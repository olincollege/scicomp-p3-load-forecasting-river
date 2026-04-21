"""
An LSTM-based forecasting model that uses the past 24 hours of load data to predict the next hour's load.
"""

from typing import Literal, Optional, Sequence
from common.model import ForecastingModel
import pandas as pd
import torch
import torch.nn as nn

class OneDayLSTM(ForecastingModel):
    ModelInputData = list[float] # load at t-1 to load at t-24
    def __init__(self):
        """
        Initialize the model and set up the device.
        """
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" # type: ignore # there should always be an accelerator available, even if it's "cpu"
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
        # inputs: load at t-1 to load at t-24
        # outputs: load at t
        model = nn.Sequential(
            LSTMWrapper(nn.LSTM(input_size=24, hidden_size=16, num_layers=2, batch_first=True)),
            nn.Linear(16, 1)
        )
        self.model = model.to(self.device)
    
    def save_model(self, path: Optional[str] = None) -> None:
        if path is None:
            path = "models/one_day_lstm.pth"
        torch.save(self.model.state_dict(), path)

    @staticmethod
    def load_model(path: Optional[str] = None) -> "OneDayLSTM":
        """
        Load the model from disk, defaulting to the path "models/one_day_lstm.pth".
        """
        if path is None:
            path = "models/one_day_lstm.pth"
        model = OneDayLSTM()
        model.model.load_state_dict(torch.load(path, map_location='cpu'))
        return model
    
    def load_dataset_from_file(self, file_path: str) -> list[tuple[ModelInputData, float]]:
        """Load a dataset from the given CSV, and parse it to the form the model expects as input.
        Expects a CSV with a datetime column and a load_mwh column, where datetime is in a format
        that can be parsed by pandas, and load_mwh is a float representing the load in megawatt-hours at that datetime.
        The returned sequence is a list of input-output pairs.
        """
        try:
            df = pd.read_csv(file_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find dataset file {file_path}. Make sure you've extracted/downloaded and partitioned your data.")
        
        
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
        data = []

        for i in range(24, len(df)):
            input_data = [df["load_mwh"].iloc[i-j] for j in range(1, 25)]
            target = df["load_mwh"].iloc[i]
            data.append((input_data, target))
        
        return data
    
    def train(self, train_data: Sequence[tuple[ModelInputData, float]], num_epochs: int = 1000, output_path: Optional[str] = None) -> None:
        """
        Train the model on the given training data, and save the resulting model to disk.
        train_data is intended to be the output of load_dataset('train').
        """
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
        """
        Use the model to predict the load for the given test data, which is a sequence of ModelInputData.
        Returns a sequence of predicted load values corresponding to each input in the test data.
        """
        X_test = torch.tensor(test_data, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input=X_test)
        return outputs.squeeze(1).tolist()

model_class = OneDayLSTM