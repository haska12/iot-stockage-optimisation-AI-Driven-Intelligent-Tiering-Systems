# Setup and Run Guide

This guide matches the current repository scripts and configuration. Run commands from the project root (`app-v2`) with the `DRQNAenv_v2` Conda environment activated.

## 1. Python Environment

Activate the existing Conda environment, then install the declared requirements and packages used by optional scripts but not listed in `requirements.txt`:

```powershell
conda activate DRQNAenv_v2
python -m pip install --upgrade pip
pip install -r requirements.txt pyarrow tqdm confluent-kafka fastapi uvicorn pymongo
```

Install a PyTorch build appropriate for the machine if the default installation does not match the available CPU/GPU. The agent device is configured in `confige/agent_config.yaml`. On Windows, PyTorch may also require the Microsoft Visual C++ Redistributable: [latest supported downloads](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

Check the key runtime packages:

```powershell
python -c "import torch, pyspark, pyarrow; print('torch', torch.__version__); print('pyspark', pyspark.__version__); print('pyarrow', pyarrow.__version__)"
```

## 2. Prepare Data

Download the Tencent Cloud Virtual Disk Traces ZIP dataset and save it as `data/raw_data_ziped/Cloud_Disk_dataset.zip`. The extraction script reads disk load data from that archive, combines up to 10 million rows, and creates `data/raw_data/raw_10M_data.parquet`. It creates each row's `volume_id` from the corresponding ZIP member path under `Cloud_Disk_dataset/disk_load_data/` (replacing `/` with `__`), so the identifier represents the source disk file. Run it from the repository root:

```powershell
python data/exploratory_data_analysis/extract_raw_data.py
```

Then clean and chronologically split the raw trace, generate the feature tensors, and fit scalers on the training split:

```powershell
python data/processed_data/clean_procees_data.py
```

This creates three five-feature tensors in `data/process_data/`, the raw online trace in the same directory, and training-fitted scalers in `data/scaler/scalers.json`. See [DATA_SPLITS.md](DATA_SPLITS.md) for definitions and boundary behavior.

## 3. Start Docker Services

Install and start Docker Desktop, then launch the services from the repository root:

```powershell
docker compose up -d
docker compose ps
```

The compose file includes Kafka, Kafka UI, Redis, Spark, HDFS, MongoDB, InfluxDB, and MLflow. Useful local interfaces are Kafka UI at `http://localhost:8081`, HDFS NameNode at `http://localhost:9870`, Spark Master at `http://localhost:8080`, and MLflow at `http://localhost:5000`.

The compose file exposes Kafka's host listener on port `29092` and advertises `localhost:29092` to host clients. Set `bootstrap_servers: "localhost:29092"` in `confige/kafka_config.yaml` before running the host-side producer, and pass `--bootstrap_servers localhost:29092` to the consumer. The consumer also requires the Kafka/Spark JARs already present in `jars/`, Java available on `PATH`, and a valid `jars_dir` in `confige/sparck_config.yaml`.

## 4. Train and Evaluate

Train from the generated tensor files. Omit the row-limit options (or set them to `0`) to use the full training and validation tensors:
far too slow 30mint to epoch

```powershell
python script/train.py --model pure_lstm  --epochs 16 --max-steps 1000 --train-limit 0 --val-limit 400000 --save-destination "Both" --no-mongo
```

python script/train.py --model dqn --epochs 16 --max-steps 1000 --train-limit 0 --val-limit 100000 --save-destination "Both" --no-mongo
faster

```powershell
python script/train.py --model dqn  --epochs 16 --max-steps 1000 --train-limit 0 --val-limit 400000 --save-destination "Local Only" --no-mongo
```

The supported model choices are `drqn`, `dqn`, `double_dqn`, and `pure_lstm`. Training reads defaults from `confige/agent_config.yaml` and model-specific YAML configuration. The selected final model is saved as `models/<Model-ID>.pt`; per-epoch and final metrics use that ID under `metrics/`. Use `--save-destination "MLflow Only"` or `"Both"` to control final-model storage. Early-stopping and replay options can be set with `--pretrain-epochs`, `--min-td-epochs`, `--confirm-epochs`, `--patience`, and `--replay-refresh-size`.

Run offline evaluation only after a compatible checkpoint exists:

```powershell
python script/test_offline.py --model drqn --test-data data/process_data/test_offline_features.pt --limit 10000 --no-mongo --no-mlflow
```

Training and evaluation logs are stored in `metrics/`; MLflow and MongoDB logging can be enabled by omitting the disable flags and configuring the corresponding YAML files.

## 5. Run Streaming Replay

Start the Spark consumer in one terminal:

```powershell
python script/run_consumer.py --topic iot-storage-workload --bootstrap_servers localhost:29092 --checkpoint_dir data/spark_checkpoints
```

In a second terminal, replay the online trace to Kafka:

```powershell
python script/run_kafka_producer.py --topic iot-storage-workload --parquet_file_path data/process_data/test_online_raw.parquet --playback_speed 10 --batch_size 5000 --max_records 50000
```

The Spark pipeline reads scalers from `data/scaler/scalers.json` and stores per-volume feature states and sequences in Redis. Check a volume with:

```powershell
python script/runr_test_helth_check.py --redis_host localhost --redis_port 6379 --volume_ids vol-001 vol-002
```

## 6. Dashboard and API

Start the Streamlit dashboard from the repository root:

```powershell
python -m streamlit run src/dashboard/app.py
```

For the FastAPI service, install the optional packages above and run:

```powershell
python script/run_fast_api_endpoint.py
```

The API listens at `http://127.0.0.1:8000`; interactive endpoint documentation is available at `http://127.0.0.1:8000/docs`.

## Stop Services

```powershell
docker compose down
```

Add `-v` only when intentionally deleting the persisted Docker volumes and their service data.
