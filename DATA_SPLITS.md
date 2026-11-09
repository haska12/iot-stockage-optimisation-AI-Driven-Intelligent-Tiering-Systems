# Dataset Splits and Feature Engineering

This document describes the implementation in `data/processed_data/clean_procees_data.py` for the Master's PFE on advanced Big Data and AI applications. The pipeline prepares Tencent Cloud virtual disk traces for sequential storage-tiering experiments.

## Input and Execution

Activate the `DRQNAenv_v2` Conda environment and run from the repository root. The script reads `data/raw_data/raw_10M_data.parquet` and requires timestamp, read/write IOPS, and disk-usage data. Preserve `volume_id` in the trace: when present, rolling frequency and last-access recency are computed independently for each volume, matching the streaming feature pipeline.

```powershell
conda activate DRQNAenv_v2
python data/processed_data/clean_procees_data.py
```

The script removes exact duplicate rows, converts `timestamp` to datetime, sorts by timestamp, splits the records, fits scalers on the training split only, derives train/validation/offline-test tensors, and saves the final online split as raw Parquet.

## Chronological Splits

The implementation computes timestamp quantiles at 60%, 75%, and 90%. It then uses these inclusive/exclusive boundaries:

| Split        | Timestamp rule           | Intended share |
| ------------ | ------------------------ | -------------: |
| Train        | `timestamp <= q60`       |            60% |
| Validation   | `q60 < timestamp <= q75` |            15% |
| Offline test | `q75 < timestamp <= q90` |            15% |
| Online test  | `timestamp > q90`        |            10% |

These are timestamp quantiles, not row-index cuts. Repeated timestamps at a boundary are kept together, so actual row percentages can differ from the nominal proportions. The code reports resulting shares and checks chronological ordering between splits.

## Train-Fitted Scaling and Feature State

The scaler is computed using training rows only and saved to `data/scaler/scalers.json`. Rolling IOPS uses a 15-minute time window on `read_IOPS + write_IOPS`; if `volume_id` exists, the rolling window is grouped per volume. The saved values are `max_freq`, `max_recency`, `q33`, `q66`, `anchor_time`, `max_size_gb` (1000 GB), and `age_norm_window` (10,080 minutes).

Each tensor row has five `float32` values in this order:

| Index | Feature      | Implementation                                                                                                                                                                            |
| ----: | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|     0 | Frequency    | 15-minute rolling total IOPS divided by the training `max_freq`.                                                                                                                          |
|     1 | Recency      | Seconds since the volume's most recent positive total IOPS, clipped to `[0, 3600]`, then divided by training `max_recency`. Before a first active event, recency defaults to 300 seconds. |
|     2 | Size         | `(disk_usage / 1024) / 1000`; source `disk_usage` is treated as MB by this conversion.                                                                                                    |
|     3 | Age          | Minutes since the first training timestamp divided by 10,080. This value is not clipped and may exceed 1 on later data.                                                                   |
|     4 | Current tier | `0` Hot when frequency is above `q66`; `1` Warm when above `q33` and at or below `q66`; otherwise `2` Cold. These are discrete tier IDs, not values normalized to `[0, 1]`.               |

NaN values are converted to zero and positive/negative infinity to 1/0 by `numpy.nan_to_num`. Training maxima and tier thresholds are reused for validation and offline test. No local tier quantiles are computed for those splits.

The preprocessing function derives each split separately. Therefore the rolling-frequency and recency histories begin within each split rather than carrying a prior split's final window into the next split. The online file remains raw; the Spark consumer uses the persisted `data/scaler/scalers.json` for live feature scaling.

## Generated Artifacts

| Output             | Location                                     | Contents                                             |
| ------------------ | -------------------------------------------- | ---------------------------------------------------- |
| Training state     | `data/process_data/train_features.pt`        | Tensor of shape `[N_train, 5]`                       |
| Validation state   | `data/process_data/val_features.pt`          | Tensor of shape `[N_val, 5]`                         |
| Offline-test state | `data/process_data/test_offline_features.pt` | Tensor of shape `[N_offline, 5]`                     |
| Online-test trace  | `data/process_data/test_online_raw.parquet`  | Unscaled records from the final chronological split  |
| Fitted scalers     | `data/scaler/scalers.json`                   | Training-only normalization and tier-boundary values |

Related implementation: `get_data`, `remove_duplicate`, `sort_by`, `split_data_set`, `compute_recency`, `get_train_scalers`, `derive_features`, and `save_training_scaler` are all defined in `data/processed_data/clean_procees_data.py`.
