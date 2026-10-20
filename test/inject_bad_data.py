import json
from kafka import KafkaProducer

# Remove value_serializer from producer level so we can send both dicts and raw bytes
PRODUCER = KafkaProducer(
    bootstrap_servers="localhost:9092"
)

TOPIC = "iot-storage-workload"

# Test Payloads
TEST_CASES = [
    {"raw": "corrupted_non_json_string!!!"},  # Invalid JSON syntax
    {"volume_id": "vol-999", "read_IOPS": 100.0},  # Missing timestamp
    {"timestamp": "2026-03-30T10:00:00", "read_IOPS": 50.0},  # Missing volume_id
]

print(f"Injecting {len(TEST_CASES)} malformed test messages to '{TOPIC}'...")

for msg in TEST_CASES:
    if "raw" in msg:
        # Encode string directly to bytes
        payload_bytes = msg["raw"].encode("utf-8")
    else:
        # Serialize dict to JSON string, then encode to bytes
        payload_bytes = json.dumps(msg).encode("utf-8")
        
    PRODUCER.send(TOPIC, value=payload_bytes)

PRODUCER.flush()
print("Messages sent successfully.")