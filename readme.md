# Tencent Cloud Virtual Disk Workload Analysis and Intelligent Storage Tiering

This repository contains a Master's PFE project for **Advanced Applications in Big Data and AI**. It explores how chronological workload data, distributed stream processing, and deep reinforcement learning can support intelligent multi-tier storage decisions.

The implementation covers batch preprocessing of Tencent Cloud virtual disk traces, DRQN/DQN-family agent training and evaluation, Kafka replay, Spark streaming feature processing, a Redis feature store, and a Streamlit dashboard. Docker Compose provides the local infrastructure used by the streaming and tracking components.

## Project Workflow

```text
Tencent virtual-disk Parquet trace
    -> deduplication, chronological split, train-fitted scalers
    -> PyTorch feature tensors + raw online-test Parquet
    -> model training and offline evaluation

Online replay:
Parquet -> Kafka -> Spark feature pipeline -> Redis feature store
                                      -> dashboard / FastAPI queries
```

The tier state feature uses three discrete IDs: `0 = Hot`, `1 = Warm`, and `2 = Cold`. A model action space of four actions is configured separately (`NOOP`, `HOT`, `WARM`, `COLD`). See [DATA_SPLITS.md](DATA_SPLITS.md) for the exact feature and split implementation.

## Quick Start

Activate the `DRQNAenv_v2` Conda environment and install the packages in `requirements.txt` plus the additional runtime packages described in [how_to_run_setup.md](how_to_run_setup.md). Download the Tencent Cloud Virtual Disk Traces ZIP dataset and place it at `data/raw_data_ziped/Cloud_Disk_dataset.zip`. From the repository root, extract and convert up to 10 million rows into the raw Parquet file, then clean and split the data and generate the training scalers:

```powershell
python data/exploratory_data_analysis/extract_raw_data.py
python data/processed_data/clean_procees_data.py
```

This writes tensors and the online-test Parquet file to `data/process_data/`, and fitted scaler metadata to `data/scaler/scalers.json`.

Train a configured model and run offline evaluation after preprocessing. The training/validation limits default to `0` (all rows); pass a positive limit to cap either tensor:

```powershell
python script/train.py --model drqn --model-id drqn_cli_run --epochs 5 --max-steps 1000 --train-limit 100000 --val-limit 10000 --save-destination "Local Only" --no-mongo
python script/test_offline.py --model drqn --test-data data/process_data/test_offline_features.pt --limit 10000 --no-mongo --no-mlflow
```

The final model and training metrics are named with the supplied Model ID. Choose `--save-destination "Local Only"`, `"MLflow Only"`, or `"Both"`; advanced stopping and replay settings are available through `--pretrain-epochs`, `--min-td-epochs`, `--confirm-epochs`, `--patience`, and `--replay-refresh-size`.

Start the interactive dashboard from the project root:

```powershell
python -m streamlit run src/dashboard/app.py
```

The dashboard includes training, offline evaluation, online testing, a rule-based S3 baseline simulator, model management, and model comparison. More complete Windows setup and streaming commands are in [how_to_run_setup.md](how_to_run_setup.md).

## Dashboard Guide

Launch the dashboard from the repository root with `python -m streamlit run src/dashboard/app.py`. Choose a page from the sidebar. The sidebar also reports PyTorch and backend-service status; the app tries to start Docker Compose on launch, but if services are not ready, start them with `docker compose up -d` and check the initialization log.

### Training

1. Choose a model architecture (`drqn`, `dqn`, `double_dqn`, or `pure_lstm`) and give the run a Model ID. Architecture changes load that model's configured defaults.
2. Set the main training options:

| Option             | What it controls                                                                                                            |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| Learning rate      | Optimizer step size.                                                                                                        |
| Batch size         | Number of training sequences per update.                                                                                    |
| Hidden size        | Model hidden-layer width; retain it when loading the checkpoint later.                                                      |
| Epochs             | Maximum training passes. Choose more than Pretrain epochs plus Min TD epochs if early stopping is expected to be available. |
| Steps per epoch    | Number of training updates in each epoch.                                                                                   |
| Tensor train limit | Maximum training rows loaded; `0` uses all rows.                                                                            |
| Validation limit   | Number of validation rows used for checkpoint evaluation.                                                                   |
| Accuracy threshold | Validation checkpoint/early-stop target, subject to the other model-selection gates.                                        |

3. Open **Advanced: stopping & replay settings** to set behavior-cloning pretrain epochs, minimum TD epochs before stopping, consecutive confirmation epochs for the accuracy target, patience in TD epochs, and replay sequences refreshed per epoch.
4. Confirm the training and validation tensor paths. Choose **Local Only**, **MLflow Only**, or **Both**, then select **Start Training**. The page streams epoch progress, loss, accuracy, precision, F1, reward, a confusion matrix, and recent epoch results. A checkpoint is retained only when it meets the configured selection gates; model registration/save destination follows the selected option.

### Offline Evaluation

Select a saved model, confirm its hidden size, choose the offline tensor path, and set the data limit (`0` evaluates all available sequence windows). MongoDB and MLflow logging are optional checkboxes. Select **Run Offline Test** to view accuracy, macro precision/recall/F1, reward, SLO compliance, storage cost, action distribution, and confusion matrix. Save the metrics locally or download them as CSV.

### Online Testing

Online Testing replays a raw Parquet trace through Kafka and Spark, reads feature sequences from Redis, and runs the selected saved agent against the storage-tiering environment. Prepare the trace and training scalers first (see [DATA_SPLITS.md](DATA_SPLITS.md)); the trace must preserve a volume identifier. Start Docker services and ensure the Spark JARs and Java runtime are available. For host-side Kafka access with this Compose setup, set `bootstrap_servers: "localhost:29092"` in `confige/kafka_config.yaml` before opening a test.

1. Select a saved model and a raw Parquet trace, normally `data/process_data/test_online_raw.parquet`.
2. Set **Data limit** to bound the number of trace records and **Kafka produce speed** to control replay rate. Start around `100x`; reduce the multiplier if Spark lag grows. The test creates run-specific volume IDs so earlier test histories are not reused.
3. Configure Kafka partitions, SLO latency (`0` uses the environment configuration), Hot/Warm/Cold capacities, initial occupancy percentages, and the maximum agent decisions handled per refresh. Keep **Hidden size** consistent with the trained model; `0` uses its registry value.
4. Choose whether to save results locally, to MLflow, both, or not at all, then select **Start online test**.

The live view reports producer and Spark throughput, Kafka lag, agent decisions and inference time, tier placement/occupancy, estimated cost, latency, reward, and SLO violations. The run finishes when its data limit is reached or the producer completes; **Stop and finish** stops replay and waits for Kafka lag to drain. You can then start a new test.

### Other Pages

- **Rule-Based (S3) Baseline Simulator** replays a selected Parquet trace using an access-frequency policy. Choose the environment configuration, warm/cold idle-event thresholds, and record limit. It reports tier decisions, cost, latency, migrations, and SLO results; it is a simulated baseline and does not enforce physical tier capacity.
- **Model Management** filters and sorts saved models, reviews training/offline/online metrics, downloads the catalog, and deletes selected models and optionally their metric history.
- **Model Comparison** compares two or more saved models using available validation, offline, and online metrics and provides a CSV export.

## Repository Map

| Path                                        | Purpose                                                                       |
| ------------------------------------------- | ----------------------------------------------------------------------------- |
| `data/processed_data/clean_procees_data.py` | Batch cleanup, chronological splitting, feature generation, and scaler export |
| `script/train.py`                           | CLI model training                                                            |
| `script/test_offline.py`                    | CLI offline checkpoint evaluation                                             |
| `script/run_kafka_producer.py`              | Replay Parquet events to Kafka                                                |
| `script/run_consumer.py`                    | Start the Spark-to-Redis streaming consumer                                   |
| `src/agent/`                                | DQN, Double DQN, DRQN, and LSTM agent implementations                         |
| `src/streaming/`                            | Kafka producer/consumer and dead-letter processing                            |
| `src/dashboard/`                            | Streamlit dashboard and workflows                                             |
| `src/serving/api.py`                        | FastAPI state, health, and recommendation endpoints                           |
| `confige/`                                  | Agent, environment, service, and pipeline YAML configuration                  |
| `checkpoints/`, `metrics/`, `mlruns/`       | Model checkpoints and generated run/metric artifacts                          |

## Configuration and Data

Run commands from the repository root because configuration and data paths are relative. Important settings are in `confige/agent_config.yaml`, `confige/env_config.yaml`, `confige/kafka_config.yaml`, `confige/Redis_config.yaml`, and `confige/sparck_config.yaml`. Keep the `volume_id` column in source data for volume-isolated streaming features.

The compose file starts Kafka, Kafka UI, Redis, Spark master/worker, HDFS, MongoDB, InfluxDB, and MLflow. Services are optional for batch preprocessing; MongoDB and MLflow logging can be disabled for CLI training and evaluation with `--no-mongo` and `--no-mlflow`.

## Acknowledgements

The workload traces are from [Tencent Cloud Virtual Disk Traces](https://github.com/Tencent/Cloud-Volume-Workload-Traces#tencent-cloud-virtual-disk-traces). We thank Difan Tan and Jiawei Li of Huazhong University of Science and Technology for their analysis and anonymization of the data.
