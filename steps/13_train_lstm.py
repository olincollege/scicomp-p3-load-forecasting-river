"""
Train a simple ANN on the ISO-NE load data, and save the model to disk.
"""

from common.models.naive_lstm import NaiveLSTM

def main():
    model = NaiveLSTM()
    train_data = model.load_dataset_from_file("train")
    model.train(train_data)
    
if __name__ == "__main__":
    main()