"""
Load the most recent load data, then use that to make a prediction about the next hour.
"""

from common import ui
from common.data_processing import process_and_concatenate_neiso_data, FINAL_DATA_COLUMNS
import datetime
import os
import tempfile
import zipfile
import matplotlib.pyplot as plt

def main():
    print("Go to the NE-ISO hourly demand data page: ")
    print("https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys")
    print(f"press 'Search Historical Data,' and save to ~/Downloads/historical.zip the last 8 days of historical data ({(datetime.datetime.now() - datetime.timedelta(days=8)).strftime('%m/%d/%Y')} to {datetime.datetime.now().strftime('%m/%d/%Y')}).")
    input("Press Enter once you've downloaded that historical.zip file.")
    if not os.path.exists(os.path.expanduser("~/Downloads/historical.zip")):
        print("historical.zip not found in ~/Downloads. Please download the file and try again.")
        return
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        with zipfile.ZipFile(os.path.expanduser("~/Downloads/historical.zip"), 'r') as zip_ref:
            zip_ref.extractall(tmp_dir)
        data_files = [os.path.abspath(os.path.join(tmp_dir, f)) for f in os.listdir(tmp_dir) if f.startswith("rt_hourlysysload_")]
        if not data_files:
            print("No data files found in the zip file. Please check the contents of the zip file and try again.")
            return
        data_files.sort()  # Ensure files are in order based on their date
        df = process_and_concatenate_neiso_data(data_files)
        df.to_csv(os.path.join(tmp_dir, "latest_data.csv"), index=False, columns=FINAL_DATA_COLUMNS)
        
        model = ui.get_preloaded_model_interactive()
        print(f"Loaded model: {model.__class__.__name__}")
        latest_data = model.load_dataset_from_file(os.path.join(tmp_dir, "latest_data.csv"))
    
    print("Making prediction for the last hour...")
    predictions = model.predict([input_data for input_data, _ in latest_data])
    print(f"Predicted load for the last hour: {predictions[-1]:.2f} MWh")
    print(f"Actual load for the last hour: {latest_data[-1][1]:.2f} MWh")

    # plot the data we have, and the prediction for the last hour
    fig = plt.figure()
    plt.plot(df["datetime"], df["load_mwh"].astype(float), label="Historical Load")
    plt.plot(df["datetime"][len(df)-len(predictions):], predictions, label="Predicted Load", linestyle="--")
    plt.scatter(df["datetime"][len(df)-1], latest_data[-1][1], color="blue", label="Actual Last Hour")
    plt.scatter(df["datetime"][len(df)-1], predictions[-1], color="red", label="Predicted Last Hour")
    fig.autofmt_xdate()
    plt.xlabel("Time")
    plt.ylabel("Load (MWh)")
    plt.title("Load Forecasting")
    plt.tight_layout()
    plt.legend()
    plt.show()
