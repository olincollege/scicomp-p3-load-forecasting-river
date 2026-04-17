"""
Helper functions for processing raw data.
"""

import pandas as pd

PRELIM_DATA_COLUMNS = ["date", "hour", "load_mwh"]
FINAL_DATA_COLUMNS = ["datetime", "load_mwh"]

def process_and_concatenate_neiso_data(data_files: list[str]) -> pd.DataFrame:
    """
    Take a list of absolute paths to .csv files downloaded from the NE-ISO site, parse them, and concatenate them into a single dataframe.
    """
    df = pd.DataFrame(columns=PRELIM_DATA_COLUMNS)
    
    for data_file in data_files:
        print(f"Processing {data_file}...")
        # these data files have a weird format
        # the first column is a 1-len string that encodes the row type, like "C" for comment, "H" for header, and "D" for data
        # we can skip the comment rows and header rows
        # then we can read the data rows into a dataframe
        with open(data_file, "r") as f:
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
    return df