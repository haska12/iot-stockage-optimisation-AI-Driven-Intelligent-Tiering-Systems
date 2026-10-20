from kafka import KafkaAdminClient
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError

# Connect to the local Kafka broker
admin_client = KafkaAdminClient(
    bootstrap_servers="localhost:9092",
    client_id="topic_manager"
)

# Define topic settings
topic_name = "user-activity-log"
num_partitions = 3          # Topic Partitioning
replication_factor = 2      # Replication Factor

# Retention Policy set to 7 days in milliseconds
retention_ms = "604800000"
topic_configs = {"retention.ms": retention_ms}

new_topic = NewTopic(
    name=topic_name,
    num_partitions=num_partitions,
    replication_factor=replication_factor,
    topic_configs=topic_configs
)

try:
    admin_client.create_topics(new_topics=[new_topic], validate_only=False)
    print(f"Topic '{topic_name}' created successfully.")
except TopicAlreadyExistsError:
    print(f"Topic '{topic_name}' already exists.")
finally:
    admin_client.close()