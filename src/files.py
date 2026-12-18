
import pandas as pd
import glob
import zipfile
import numpy as np
import pickle
import urllib.request
import os

zip_path = "options_sample_2022H2.zip"

url = "https://historicaldata.net/file/options_sample_2022H2.zip"

# Download the ZIP file
if not os.path.exists(zip_path):
    urllib.request.urlretrieve(url, zip_path)

# Extract the ZIP file
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall("options_data")

# Read all options CSV files
files = glob.glob(
    "options_data/day_by_date/*_options.csv"
)

data = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

# Save processed data
data.to_pickle("option_data.pkl")

print("Dataset successfully downloaded and processed!")
print(f"Total observations: {len(data):,}")
