"""
Parse the CSV files from [ISO-NE data](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys),
and save it as as a single file for later use.
"""

import pandas as pd
import os

PRELIM_DATA_COLUMNS = ["date", "hour", "load_mwh"]
FINAL_DATA_COLUMNS = ["datetime", "load_mwh"]

def main():
    data_files = [f for f in os.listdir("data/raw") if f.startswith("rt_hourlysysload_")]
    data_files.sort()  # Ensure files are in order based on their date

    df = pd.DataFrame(columns=PRELIM_DATA_COLUMNS)
    
    for data_file in data_files:
        print(f"Processing {data_file}...")
        # these data files have a weird format
        # the first column is a 1-len string that encodes the row type, like "C" for comment, "H" for header, and "D" for data
        # we can skip the comment rows and header rows
        # then we can read the data rows into a dataframe
        with open(f"data/raw/{data_file}", "r") as f:
            lines = f.readlines()
            data_lines = [line for line in lines if line.startswith('"D"')]
            print(f"Found {len(data_lines)} data lines in {data_file}.")
            # strip the row type from the beginning of each line, and split the remaining string by commas
            data = [line[4:].strip().replace('"', '').split(",") for line in data_lines]
            df = pd.concat([df, pd.DataFrame(data, columns=PRELIM_DATA_COLUMNS)], ignore_index=True)
    
    # ok now we have all the data, but the dates are in a weird format
    # first: added dst hours are "02X". This will throw off the later parsing, so remove those rows (it's only ~7 data points)
    df = df[~df["hour"].str.contains("X")]
    # we can convert the date and hour columns into a single datetime column
    df["datetime"] = pd.to_datetime(df["date"], format="%m/%d/%Y") + pd.to_timedelta(df["hour"].astype(int) - 1, unit="h")
    df = df[["datetime", "load_mwh"]]

    print(f"Found {len(df)} total data points across {len(data_files)} files. Saving to data/processed/iso_ne_load.csv...")

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/iso_ne_load.csv", index=False, columns=FINAL_DATA_COLUMNS)

if __name__ == "__main__":
    main()