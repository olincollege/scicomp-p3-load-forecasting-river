"""
Plot the load data from ISO-NE to get a sense of what it looks like, and to check for any anomalies or trends.
"""

import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("data/processed/iso_ne_load.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.set_index("datetime", inplace=True)

    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["load_mwh"], label="Load (MWh)")
    plt.title("ISO-NE Load Data")
    plt.xlabel("Date")
    plt.ylabel("Load (MWh)")
    plt.legend()
    plt.grid()
    plt.show()