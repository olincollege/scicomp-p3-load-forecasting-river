"""
Train any of the models in common.models on the training data, and save the resulting model to disk.
"""

import os
import importlib

def main():
    models_dir = "common/models"
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".py") and f != "__init__.py"]
    model_choice = input(f"Choose a model to train from the following options: {', '.join(model_files)}\n")
    if model_choice not in model_files:
        print(f"Invalid choice: {model_choice}. Please choose a valid model file from the list.")
        return
    model_name = model_choice[:-3]  # remove .py extension
    module = importlib.import_module(f"common.models.{model_name}")
    model_class = module.model_class  # every model file should define a variable model_class that points to the model class defined in that file
    model = model_class()
    print(f"Loaded model: {model.__class__.__name__}")
    num_epochs = int(input("Enter the number of epochs to train for: "))
    output_path = input("Enter the path to save the trained model (press Enter to use default path): ")
    if not output_path:
        output_path = None
    
    train_data = model.load_dataset("train")
    model.train(train_data, num_epochs=num_epochs, output_path=output_path)
    print(f"Model trained and saved to {output_path if output_path else 'default path'}")
    
if __name__ == "__main__":
    main()