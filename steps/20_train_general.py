"""
Train any of the models in common.models on the training data, and save the resulting model to disk.
"""

import os
import importlib
from common import ui

def main():
    model_class = ui.get_model_class_interactive()
    model = model_class()
    num_epochs = int(input("Enter the number of epochs to train for: "))
    output_path = input("Enter the path to save the trained model (press Enter to use default path): ")
    if not output_path:
        output_path = None
    
    train_data = model.load_dataset_from_file("train")
    model.train(train_data, num_epochs=num_epochs, output_path=output_path)
    print(f"Model trained and saved to {output_path if output_path else 'default path'}")
    
if __name__ == "__main__":
    main()