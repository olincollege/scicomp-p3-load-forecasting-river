"""
Load every model in the models directory and compare their performance on the test set. Show the RMSE, MAE, and MAPE for each model.
"""

import os
import importlib

def main():
    # grab all the model files
    models_dir = "common/models"
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".py") and f != "__init__.py"]
    results = []
    for model_file in model_files:
        # correlate each model to its weight files
        model_name = model_file[:-3]  # remove .py extension
        module = importlib.import_module(f"common.models.{model_name}")
        model_class = module.model_class  # every model file should define a variable model_class that points to the model class defined in that file

        weight_files = [f for f in os.listdir("models") if f.startswith(model_name) and f.endswith(".pth")]
        if not weight_files:
            print(f"No weight files found for {model_name}. Skipping.")
            continue
        for file in weight_files:
            print(f"Found weight file for {model_name}: {file}")
            # actually load the model and evaluate it on the validation set to get the metrics
            model = model_class.load_model(os.path.join("models", file))
            val_data = model.load_dataset("val")
            _, rmse, mae, mape = model.predict_and_get_metrics(val_data)
            results.append((file, rmse, mae, mape))
    
    # also compare to the results from the paper
    results.append(("Benchmark (ISO-NE 1)", 85.12, 58.96, 0.4))
    results.append(("Benchmark (ISO-NE 2)", 85.31, 62.23, 0.46))
    
    print("\n-----------------------------------------")
    print("Model Performance on Validation Set:")
    print(f"{'Model':<30} {'RMSE':<10} {'MAE':<10} {'MAPE':<10}")
    for model_name, rmse, mae, mape in results:
        print(f"{model_name:<30} {rmse:<10.1f} {mae:<10.1f} {mape:<10.2f}")

if __name__ == "__main__":
    main()
    