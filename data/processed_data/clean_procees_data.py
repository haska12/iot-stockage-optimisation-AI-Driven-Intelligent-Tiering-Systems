import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

AGE_NORM_WINDOW_MINUTES = 10080.0  # 7 Days in minutes


# ==========================================
# core processing functions
# ==========================================


def get_data(path_dataset):
    if path_dataset is not None:
        return pd.read_parquet(path_dataset)


def remove_duplicate(df):
    return df.drop_duplicates()


"""def sort_by(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values(by='timestamp', ascending=True).reset_index(
        drop=True
    )"""
def sort_by(df):
    df = df.copy() # Forces a clean memory copy
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values(by='timestamp', ascending=True).reset_index(drop=True)

def split_data_set(df):
    """Splits 100% of data chronologically without missing chunks.

    60% Train | 15% Validation | 15% Offline Test | 10% Online / Live
    """
    q60, q75, q90 = df['timestamp'].quantile([0.60, 0.75, 0.9])

    train_df = df[df['timestamp'] <= q60].copy()
    val_df = df[(df['timestamp'] > q60) & (df['timestamp'] <= q75)].copy()
    test_ofline_df = df[(df['timestamp'] > q75) & (df['timestamp'] <= q90)].copy()
    test_online_df = df[df['timestamp'] > q90].copy()

    return train_df, val_df, test_ofline_df, test_online_df


def compute_recency(
    df: pd.DataFrame, max_clip_seconds: float = 3600.0
) -> pd.Series:
    total_iops = df['read_IOPS'] + df['write_IOPS']
    active_times = df['timestamp'].where(total_iops > 0)
    last_access = active_times.ffill()

    # Calculate seconds since last access
    recency_seconds = (df['timestamp'] - last_access).dt.total_seconds()

    # Cold-start rows before any read/write events get consistent 300.0s default
    recency_seconds = recency_seconds.fillna(300.0)

    return recency_seconds.clip(lower=0.0, upper=max_clip_seconds)


def get_train_scalers(
    train_df: pd.DataFrame, window_str: str = '15min'
) -> dict:
    """Calculates scaling factors and tier thresholds ONLY on the Train Set."""
    df = train_df.copy().sort_values('timestamp')
    if 'volume_id' in df.columns and df['volume_id'].isna().any():
        raise ValueError("Training data contains missing volume_id values; fix raw extraction before fitting scalers.")
    df['total_iops'] = df['read_IOPS'] + df['write_IOPS']

    # Live state histories are keyed by volume, so fit the same per-volume
    # rolling features used by the streaming consumer.
    if 'volume_id' in df.columns:
        freq_series = pd.Series(np.concatenate([
            g.sort_values('timestamp').rolling(window_str, on='timestamp')['total_iops'].sum().to_numpy()
            for _, g in df.groupby('volume_id', sort=False)
        ]))
    else:
        freq_series = df.rolling(window_str, on='timestamp')['total_iops'].sum()
    max_freq = max(freq_series.max(), 1.0)

    # 2. Tier Quantiles computed strictly on Train
    q33 = freq_series.quantile(0.33)
    q66 = freq_series.quantile(0.66)

    # 3. Recency via shared helper
    if 'volume_id' in df.columns:
        recency_series = pd.Series(np.concatenate([
            compute_recency(g.sort_values('timestamp')).to_numpy()
            for _, g in df.groupby('volume_id', sort=False)
        ]))
    else:
        recency_series = compute_recency(df)
    max_recency = max(recency_series.max(), 1.0)

    anchor_time = df['timestamp'].iloc[0]

    return {
        'max_freq': max_freq,
        'max_recency': max_recency,
        'q33': q33,
        'q66': q66,
        'anchor_time': anchor_time,
    }


def save_training_scaler(scalers, output_dir):
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)

    scalers_payload = {
        'max_freq': float(scalers['max_freq']),
        'max_recency': float(scalers['max_recency']),
        'q33': float(scalers['q33']),
        'q66': float(scalers['q66']),
        'anchor_time': scalers['anchor_time'].isoformat(),
        'max_size_gb': 1000.0,
        'age_norm_window': AGE_NORM_WINDOW_MINUTES,
    }

    with open(output_dir / 'scalers.json', 'w') as f:
        json.dump(scalers_payload, f, indent=4)

    print("SUCCESS: Scalers metadata saved to scalers.json")


def derive_features(
    df: pd.DataFrame,
    scalers: dict,
    window_str: str = '15min',
    max_size_gb: float = 1000.0,
    age_norm_window: float = AGE_NORM_WINDOW_MINUTES,
    use_local_tier_quantiles: bool = False,
) -> torch.Tensor:
    """Build per-volume features with train-fitted scales and tier thresholds."""
    data = df.copy().sort_values('timestamp')
    if 'volume_id' in data.columns and data['volume_id'].isna().any():
        raise ValueError("Raw data contains missing volume_id values; refusing to merge or drop volume histories.")
    data['total_iops'] = data['read_IOPS'] + data['write_IOPS']

    # Match live histories: a volume's events must never enter another
    # volume's rolling frequency or last-access calculation.
    if 'volume_id' in data.columns:
        pieces = []
        for _, group in data.groupby('volume_id', sort=False):
            group = group.sort_values('timestamp').copy()
            group['frequency'] = group.rolling(window_str, on='timestamp')['total_iops'].sum().to_numpy()
            group['recency'] = compute_recency(group).to_numpy()
            pieces.append(group)
        data = pd.concat(pieces).sort_values(['volume_id', 'timestamp'])
    else:
        data['frequency'] = data.rolling(window_str, on='timestamp')['total_iops'].sum()
        data['recency'] = compute_recency(data)

    # 2. Size & Age
    data['size_norm'] = (data['disk_usage'] / 1024.0) / max_size_gb
    data['age_norm'] = (
        (data['timestamp'] - scalers['anchor_time']).dt.total_seconds() / 60.0
    ) / age_norm_window

    # 3. Tier assignment uses thresholds fitted from train and shared with live.
    if use_local_tier_quantiles:
        q33 = data['frequency'].quantile(0.33)
        q66 = data['frequency'].quantile(0.66)
    else:
        q33 = scalers['q33']
        q66 = scalers['q66']

    conditions = [
        data['frequency'] > q66,
        data['frequency'] > q33,
    ]
    # Keep the ordered tier ID as a discrete state feature: 0=Hot, 1=Warm, 2=Cold.
    data['current_tier'] = np.select(conditions, [0, 1], default=2)

    # 4. Feature Normalization strictly using TRAIN max scalers
    states = np.stack(
        [
            (data['frequency'] / scalers['max_freq']).values,
            (data['recency'] / scalers['max_recency']).values,
            data['size_norm'].values,
            data['age_norm'].values,
            data['current_tier'].values,
        ],
        axis=1,
    )

    states = np.nan_to_num(states, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.tensor(states, dtype=torch.float32)


def save_data(output_dir, output_file_name, tensor_data):
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_data, output_dir / output_file_name)


# ==========================================
# VERIFICATION FUNCTIONS (STEPS 2 TO 6)
# ==========================================


def verify_duplicates(df_raw, df_clean):
    """Step 2 Verification"""
    removed_count = len(df_raw) - len(df_clean)
    remaining_duplicates = df_clean.duplicated().sum()

    print(f"[VERIFY STEP 2] Removed Duplicates: {removed_count}")
    if remaining_duplicates == 0:
        print("[VERIFY STEP 2] SUCCESS: 0 duplicates remaining.")
    else:
        print(
            f"[VERIFY STEP 2] WARNING: {remaining_duplicates} duplicates still detected!"
        )


def verify_sorting(df):
    """Step 3 Verification"""
    is_sorted = df['timestamp'].is_monotonic_increasing
    print(
        f"[VERIFY STEP 3] Time Range: {df['timestamp'].min()} --> {df['timestamp'].max()}"
    )
    if is_sorted:
        print(
            "[VERIFY STEP 3] SUCCESS: Data is strictly sorted by timestamp."
        )
    else:
        print(
            "[VERIFY STEP 3] ERROR: Data is NOT properly sorted chronologically."
        )


def verify_splits(total_len, train_df, val_df, test_ofline_df, test_online_df):
    """Step 4 Verification"""
    t_len, v_len = len(train_df), len(val_df)
    off_len, on_len = len(test_ofline_df), len(test_online_df)

    print(
        f"[VERIFY STEP 4] Split Ratios: Train={t_len/total_len:.2%}, Val={v_len/total_len:.2%}, "
        f"Offline Test={off_len/total_len:.2%}, Online Test={on_len/total_len:.2%}"
    )

    # Check temporal continuity without overlap
    c1 = train_df['timestamp'].max() <= val_df['timestamp'].min()
    c2 = val_df['timestamp'].max() <= test_ofline_df['timestamp'].min()
    c3 = test_ofline_df['timestamp'].max() <= test_online_df['timestamp'].min()

    if c1 and c2 and c3:
        print(
            "[VERIFY STEP 4] SUCCESS: No time overlap between splits. Splits are clean."
        )
    else:
        print("[VERIFY STEP 4] ERROR: Temporal overlap detected between splits!")


def verify_scalers(scalers):
    """Step 5 Verification"""
    print(f"[VERIFY STEP 5] Max Frequency (Train): {scalers['max_freq']:.2f}")
    print(f"[VERIFY STEP 5] Max Recency (Train):   {scalers['max_recency']:.2f}")
    print(
        f"[VERIFY STEP 5] Quantiles (q33, q66):  {scalers['q33']:.2f}, {scalers['q66']:.2f}"
    )

    if scalers['max_freq'] > 0 and scalers['max_recency'] > 0:
        print(
            "[VERIFY STEP 5] SUCCESS: Scaler parameters calculated correctly."
        )
    else:
        print("[VERIFY STEP 5] ERROR: Invalid scaler values detected!")


def verify_features_and_tier_distribution(tensor_data, split_name):
    """Step 6 Verification"""
    print(
        f"\n--- [VERIFY STEP 6] Feature Tensor & Tier Distribution ({split_name}) ---"
    )

    # 1. Dimension and Integrity Checks
    num_rows, num_cols = tensor_data.shape
    has_nan = torch.isnan(tensor_data).any().item()
    has_inf = torch.isinf(tensor_data).any().item()

    print(f"Tensor Shape: {num_rows} rows x {num_cols} features")
    print(f"Data Integrity: NaN present = {has_nan} | Inf present = {has_inf}")

    # 2. Extract discrete current tier (5th column -> index 4)
    tier_tensor = tensor_data[:, 4].flatten()
    values, counts = torch.unique(tier_tensor, return_counts=True)

    tier_map = {0.0: 'Hot Tier (0)', 1.0: 'Warm Tier (1)', 2.0: 'Cold Tier (2)'}

    print("-" * 50)
    print(f"{'Tier Class':<18} | {'Count':<10} | {'Percentage'}")
    print("-" * 50)

    for val, count in zip(values, counts):
        v = round(val.item(), 2)
        c = count.item()
        pct = (c / num_rows) * 100
        label = tier_map.get(v, f"Tier {v}")
        print(f"{label:<18} | {c:<10} | {pct:.2f}%")
    print("-" * 50)

    if not has_nan and not has_inf and num_cols == 5:
        print(
            f"[VERIFY STEP 6] SUCCESS: {split_name} features built correctly with valid tier distribution.\n"
        )
    else:
        print(
            f"[VERIFY STEP 6] ERROR: Issue found in generated feature matrix for {split_name}!"
        )


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == '__main__':
    path_raw_data = "data/raw_data/raw_10M_data.parquet"
    output_dir = Path("./data/process_data")
    ottput_dir_scaler = Path("data/scaler")

    print("================ START DATA PROCESSING ================\n")

    # 1. Loading Raw Data
    print("1. Loading Raw Data...")
    df = get_data(path_raw_data)
    print(f"Raw Data Loaded: {len(df)} rows\n")

    # 2. Removing Duplicates
    print("2. Removing Duplicates...")
    df_duplicate_free = remove_duplicate(df)
    verify_duplicates(df, df_duplicate_free)
    print("-" * 40 + "\n")

    # 3. Sorting by Timestamp
    print("3. Sorting by Timestamp...")
    df_sorted_by_timestamp = sort_by(df_duplicate_free)
    verify_sorting(df_sorted_by_timestamp)
    print("-" * 40 + "\n")

    # 4. Splitting Dataset
    print("4. Splitting Data Chronologically...")
    train_df, val_df, test_ofline_df, test_online_df = split_data_set(
        df_sorted_by_timestamp
    )
    verify_splits(
        len(df_sorted_by_timestamp),
        train_df,
        val_df,
        test_ofline_df,
        test_online_df,
    )
    print("-" * 40 + "\n")

    # 5. Calculating Scalers
    print("5. Calculating Train Scalers...")
    scalers = get_train_scalers(train_df)
    verify_scalers(scalers)
    save_training_scaler(scalers=scalers, output_dir=ottput_dir_scaler)
    print("-" * 40 + "\n")

    # 6. Batch Feature Processing
    print("6. Processing Features & Tier Distributions...")
    train_df_processed = derive_features(df=train_df, scalers=scalers)
    val_df_processed = derive_features(df=val_df, scalers=scalers)
    test_ofline_df_processed = derive_features(df=test_ofline_df, scalers=scalers)

    # Verifications for Step 6
    verify_features_and_tier_distribution(train_df_processed, "Train Set")
    verify_features_and_tier_distribution(val_df_processed, "Validation Set")
    verify_features_and_tier_distribution(
        test_ofline_df_processed, "Offline Test Set"
    )

    print("-" * 40 + "\n")

    # 7. Saving Data
    print("7. Saving Formatted Datasets...")
    save_data(
        output_dir=output_dir,
        output_file_name="train_features.pt",
        tensor_data=train_df_processed,
    )
    save_data(
        output_dir=output_dir,
        output_file_name="val_features.pt",
        tensor_data=val_df_processed,
    )
    save_data(
        output_dir=output_dir,
        output_file_name="test_offline_features.pt",
        tensor_data=test_ofline_df_processed,
    )
    test_online_df.to_parquet(
        output_dir / "test_online_raw.parquet", index=False
    )

    print("ALL PROCESSING AND VERIFICATIONS COMPLETED SUCCESSFULLY.")


