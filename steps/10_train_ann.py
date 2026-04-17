"""
Train a simple ANN on the ISO-NE load data, and save the model to disk.
"""

from common.models.basic_ann import BasicANN

def main():
    model = BasicANN()
    train_data = model.load_dataset_from_file("train")
    model.train(train_data)
    
if __name__ == "__main__":
    main()