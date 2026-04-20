"""
Parse the CSV files from [ISO-NE data](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys),
and save it as as a single file for later use.
"""

import pandas as pd
import os
from common.data_processing import process_and_concatenate_neiso_data, FINAL_DATA_COLUMNS

def main():
    data_files = [os.path.abspath(os.path.join("data/raw", f)) for f in os.listdir("data/raw") if f.startswith("rt_hourlysysload_")]
    data_files.sort()  # Ensure files are in order based on their date
    
    if not data_files:
        print("No data files found in data/raw. Please unzip data/raw.zip so that all the rt_hourlysysload* files are in data/raw/ or run step 0 to scrape the data.")
        return

    df = process_and_concatenate_neiso_data(data_files)

    print(f"Found {len(df)} total data points across {len(data_files)} files. Saving to data/processed/iso_ne_load.csv...")

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/iso_ne_load.csv", index=False, columns=FINAL_DATA_COLUMNS)

if __name__ == "__main__":
    main()