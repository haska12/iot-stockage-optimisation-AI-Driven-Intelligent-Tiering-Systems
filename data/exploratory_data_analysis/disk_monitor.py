from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

path_raw_data="data/raw_data_ziped/Cloud_Disk_dataset.zip"
PREFIX = "Cloud_Disk_dataset/disk_load_data/"
COLUMN_NAMES = ['timestamp', 'read_IOPS', 'read_bandwidth', 'write_IOPS', 'write_bandwidth', 'disk_usage']
output_dir = Path("./data/raw_data")
import zipfile
import pandas as pd
from tqdm import tqdm

def get_data_from_zip_file(path_raw_data, data_limit=100):
    df_r = []
    total_rows = 0
    
    with zipfile.ZipFile(path_raw_data, "r") as zf:
        members = [m for m in zf.namelist() if m.startswith(PREFIX) and not m.endswith("/")]
        if not members:
            raise FileNotFoundError("No files found! Check ZIP path and prefix.")

        for member in tqdm(members, desc="Processing disks"):
            with zf.open(member) as f:
                df = pd.read_csv(f, header=None, names=COLUMN_NAMES)
                df['volume_id'] = member[len(PREFIX):].replace('/', '__')
                #df['timestamp'] = pd.to_datetime(df['timestamp'], unit='us')
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                df = df.sort_values('timestamp').reset_index(drop=True)
                
                remaining_rows = data_limit - total_rows
                
                if len(df) >= remaining_rows:
                    df_r.append(df.iloc[:remaining_rows])
                    break
                else:
                    df_r.append(df)
                    total_rows += len(df)

    return pd.concat(df_r, ignore_index=True) if df_r else pd.DataFrame(columns=COLUMN_NAMES)


# Define raw data path
#PATH_RAW_DATA = Path("data/raw_data/raw_10M_data.parquet")
PATH_RAW_DATA = Path("data/process_data/test_online_raw.parquet")


def get_data(path_dataset: str | Path) -> pd.DataFrame:
  """Loads parquet file if path is provided."""
  if path_dataset is not None and Path(path_dataset).exists():
    return pd.read_parquet(path_dataset)
  raise FileNotFoundError(f"Dataset not found at: {path_dataset}")


def analyze_raw_data(df: pd.DataFrame) -> None:
  """Prints clean EDA metrics for storage time-series data."""
  # CLI Formatting settings
  pd.set_option("display.max_columns", None)
  pd.set_option("display.width", 1000)
  pd.set_option("display.float_format", lambda x: "%.2f" % x)

  # Convert timestamp column if needed
  if "timestamp" in df.columns and not pd.api.types.is_datetime64_any_dtype(
      df["timestamp"]
  ):
    df["timestamp"] = pd.to_datetime(df["timestamp"])

  print("=================== DATA OVERVIEW ===================")
  print(f"Total Records  : {len(df):,}")
  if "timestamp" in df.columns:
    print(f"Time Range     : {df['timestamp'].min()} to {df['timestamp'].max()}")

  # Duplicate & Missing Values Check
  duplicate_count = df.duplicated().sum()
  null_counts = df.isna().sum()

  print("\n=================== QUALITY CHECKS ===================")
  print(f"Duplicate Rows : {duplicate_count:,} ({duplicate_count / len(df):.2%})")
  print("\nMissing Values per Column:")
  print(null_counts.to_string())

  # Numerical Metrics Analysis
  numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

  if numeric_cols:
    stats = df[numeric_cols].describe().T
    stats["median"] = df[numeric_cols].median()
    stats["skewness"] = df[numeric_cols].skew()
    stats["zero_pct (%)"] = (df[numeric_cols] == 0).mean() * 100

    print("\n=================== METRICS SUMMARY ===================")
    print(
        stats[
            [
                "count",
                "mean",
                "std",
                "min",
                "25%",
                "median",
                "75%",
                "max",
                "skewness",
                "zero_pct (%)",
            ]
        ]
    )


def plot_disk_usage(df: pd.DataFrame, column_name: str = "disk_usage") -> None:
  """Plots disk usage over time using matplotlib."""
  # Check for the column (with fallback for common spelling 'usage_disk')
  if column_name not in df.columns:
    alt_name = "usage_disk"
    if alt_name in df.columns:
      column_name = alt_name
    else:
      print(
          f"\n[Warning] Column '{column_name}' not found. Available columns:"
          f" {list(df.columns)}"
      )
      return

  if "timestamp" not in df.columns:
    print("\n[Warning] 'timestamp' column not found, cannot plot over time.")
    return

  # Sort by timestamp to ensure proper chronological line drawing
  df_sorted = df.sort_values("timestamp")

  # Generate plot
  plt.figure(figsize=(12, 6))
  plt.plot(
      df_sorted["timestamp"],
      df_sorted[column_name],
      linewidth=1,
      color="#1f77b4",
  )
  plt.title("Disk Usage Over Time", fontsize=14, fontweight="bold")
  plt.xlabel("Timestamp", fontsize=12)
  plt.ylabel(column_name.replace("_", " ").title(), fontsize=12)
  plt.grid(True, linestyle="--", alpha=0.6)
  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  df = get_data(PATH_RAW_DATA)
  #df=get_data_from_zip_file(path_raw_data,data_limit=100_000_000)
  analyze_raw_data(df)
  plot_disk_usage(df)