"""
Test the model.py abstract class, especially verifying that the metric calculations are correct.
"""

import pytest
from common.model import ForecastingModel

class DummyModel(ForecastingModel):
    ModelInputData = float
    def save_model(self, path: str) -> None:
        pass

    @staticmethod
    def load_model(path: str) -> "DummyModel":
        return DummyModel()
    
    def load_dataset_from_file(self, file_path: str) -> list[tuple[float, float]]:
        return [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    
    def train(self, training_data: list[tuple[float, float]]) -> None:
        pass

    def predict(self, input_data: list[float]) -> list[float]:
        return [x + 1.0 for x in input_data]
    
def test_metrics_perfect():
    model = DummyModel()
    test_data = model.load_dataset_from_file("dummy_path")
    predictions, rmse, mae, mape = model.predict_and_get_metrics(test_data)
    assert predictions == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert rmse == 0.0
    assert mae == 0.0
    assert mape == 0.0

def test_metrics_imperfect():
    model = DummyModel()
    test_data = [(1.0, 1.0), (2.0, 3.0)]
    predictions, rmse, mae, mape = model.predict_and_get_metrics(test_data)
    assert predictions == [2.0, 3.0]
    assert abs(rmse - 0.7071) < 0.01
    assert mae == 0.5
    assert mape == 50

def test_metrics_nonequal_length():
    model = DummyModel()
    predictions = [1, 2, 3]
    actuals = [1, 2]
    with pytest.raises(ValueError):
        _ = model.get_mape(predictions, actuals)
    with pytest.raises(ValueError):
        _ = model.get_mae(predictions, actuals)
    with pytest.raises(ValueError):
        _ = model.get_rmse(predictions, actuals)