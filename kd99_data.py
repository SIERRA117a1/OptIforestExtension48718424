import pandas as pd
import requests
import gzip
import os
import io

print("Starting KDDCup99 dataset preparation...")

# --- 1. Download the Data ---
# URL for the 10% version of the KDD Cup 1999 dataset
url = "http://kdd.ics.uci.edu/databases/kddcup99/kddcup.data_10_percent.gz"
output_dir = "data"
processed_file_path = os.path.join(output_dir, "kddcup99_processed.csv")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"Downloading data from {url}...")
response = requests.get(url)
response.raise_for_status()  # Ensure the download was successful

# Decompress the .gz file in memory
compressed_file = io.BytesIO(response.content)
decompressed_file = gzip.GzipFile(fileobj=compressed_file)

# --- 2. Load Data with Column Names ---
# Column names are specified by the dataset creators
col_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label"
]

df = pd.read_csv(decompressed_file, header=None, names=col_names)
print("Data loaded successfully.")

# --- 3. Preprocess the Data ---
# Identify the categorical (text-based) features
categorical_cols = ["protocol_type", "service", "flag"]

print(f"One-hot encoding categorical features: {categorical_cols}...")
# Use one-hot encoding to convert text features into numerical format
df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Process the label column
print("Processing labels: 'normal' -> 0, all attacks -> 1")
# Map 'normal.' to 0 (normal) and everything else to 1 (anomaly)
df_processed['label'] = df_processed['label'].apply(lambda x: 0 if x == 'normal.' else 1)

# Move the label column to the very end, as expected by the demo script
label_col = df_processed.pop('label')
df_processed['label'] = label_col

# --- 4. Save the Processed Data ---
df_processed.to_csv(processed_file_path, index=False, header=False)

print("-" * 50)
print(f"Success! Processed data saved to '{processed_file_path}'")
print(f"The dataset has {df_processed.shape[0]} rows and {df_processed.shape[1]} columns (after encoding).")
print("-" * 50)