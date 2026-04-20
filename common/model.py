"""
An abstract base class for forecasting models. Allows the rest of the codebase to interact with different models in a consistent way.
"""

from abc import ABC, abstractmethod
import math
from typing import Literal, Optional, Generic, Sequence, TypeVar

ModelInputData = TypeVar("ModelInputData") # generic type allowing each model to define its own input data format

class ForecastingModel(ABC, Generic[ModelInputData]):
    @abstractmethod
    def save_model(self, path: Optional[str] = None) -> None:
        """Save the model to disk."""
        pass
    
    @staticmethod
    @abstractmethod
    def load_model(path: Optional[str] = None) -> "ForecastingModel":
        """Load the model from disk."""
        pass

    @abstractmethod
    def load_dataset_from_file(self, file_path: str) -> Sequence[tuple[ModelInputData, float]]:
        """Load a dataset from a file and return it in the format for this model. The format of 
        the input data is defined by the model itself, and can be anything
        that the model needs to run. It's paired with the output data, a float representing the load at time t."""
        pass

    def load_dataset(self, name: Literal['train', 'test', 'val', 'all']) -> Sequence[tuple[ModelInputData, float]]:
        """Load a dataset by name. The dataset is expected to be in the data/processed directory, and can be one of 'train', 'test', 'val', or 'all'."""
        match name:
            case "train":
                path = "data/processed/train.csv"
            case "test":
                path = "data/processed/test.csv"
            case "val":
                path = "data/processed/val.csv"
            case "all":
                path = "data/processed/iso_ne_load.csv"
                
        return self.load_dataset_from_file(path)

    @abstractmethod
    def train(self, train_data: Sequence[tuple[ModelInputData, float]], num_epochs: int, output_path: Optional[str] = None) -> None:
        """Train the model on the given training data, and save the resulting model to disk.
        train_data is intended to be the output of load_dataset('train'), and can be in any format that the model defines."""
        pass

    @abstractmethod
    def predict(self, test_data: Sequence[ModelInputData]) -> Sequence[float]:
        """Predict the load for the given test data.
        Args:
            test_data: a sequence of input data in the format expected by the model.
        Returns:
            A sequence of predicted load values corresponding to the input test data."""
        pass

    def get_rmse(self, predictions: Sequence[float], actuals: Sequence[float]) -> float:
        """Calculate the root mean square error of the predictions."""
        if len(predictions) != len(actuals):
            raise ValueError("Predictions and actuals must be the same length to calculate RMSE.")
        return math.sqrt(sum((p - a) ** 2 for p, a in zip(predictions, actuals)) / len(predictions))
    
    def get_mae(self, predictions: Sequence[float], actuals: Sequence[float]) -> float:
        """Calculate the mean absolute error of the predictions."""
        if len(predictions) != len(actuals):
            raise ValueError("Predictions and actuals must be the same length to calculate MAE.")
        return sum(abs(p - a) for p, a in zip(predictions, actuals)) / len(predictions)

    def get_mape(self, predictions: Sequence[float], actuals: Sequence[float]) -> float:
        """Calculate the mean absolute percentage error of the predictions."""
        if len(predictions) != len(actuals):
            raise ValueError("Predictions and actuals must be the same length to calculate MAPE.")
        return 100.0 * sum(abs(p - a) / a for p, a in zip(predictions, actuals)) / len(predictions)
    
    def predict_and_get_metrics(self, test_data: Sequence[tuple[ModelInputData, float]]) -> tuple[Sequence[float], float, float, float]:
        """Predict the load for the given test data, and calculate the MAPE of the predictions.
        Args:
            test_data: a sequence of input data and actual values. Intended to be the output of load_dataset('test').
        Returns:
            A tuple of (predictions, rmse, mae, mape), where predictions is a sequence of predicted load values, and rmse, mae, and mape are the root mean square error, mean absolute error, and mean absolute percentage error of the predictions."""
        inputs, actuals = zip(*test_data)
        predictions = self.predict(inputs)

        rmse = self.get_rmse(predictions, actuals)
        mae = self.get_mae(predictions, actuals)
        mape = self.get_mape(predictions, actuals)
        
        return predictions, rmse, mae, mape

        