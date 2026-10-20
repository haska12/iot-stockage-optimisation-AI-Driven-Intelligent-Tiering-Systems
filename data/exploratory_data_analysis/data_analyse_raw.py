import pandas as pd 

from pathlib import Path

# Define raw data path
PATH_RAW_DATA = Path("data/raw_data/raw_10M_data.parquet")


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
        print(
            f"Time Range     : {df['timestamp'].min()} to {df['timestamp'].max()}"
        )

    # Duplicate & Missing Values Check
    duplicate_count = df.duplicated().sum()
    null_counts = df.isna().sum()

    print("\n=================== QUALITY CHECKS ===================")
    print(
        f"Duplicate Rows : {duplicate_count:,} ({duplicate_count / len(df):.2%})"
    )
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


if __name__ == "__main__":
    df = get_data(PATH_RAW_DATA)
    analyze_raw_data(df)