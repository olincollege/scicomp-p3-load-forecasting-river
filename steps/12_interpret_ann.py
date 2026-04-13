"""
Interpret the ANN model by looking at its weights and determining which features are most important for its predictions.
"""

import matplotlib.pyplot as plt
from common.models.basic_ann import BasicANN
def main():
    model = BasicANN.load_model()
    print("Model architecture:")
    print(model.model)
if __name__ == "__main__":
    main()