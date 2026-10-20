
import yaml
from kafka import KafkaAdminClient
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.utils .kafka_topic import kafka_topic



def get_topics_config( file_path: str = None, max_buffer_records: int = 100000) -> dict:
        data = {}
        if file_path is None:
             return
    
        path_to_open = file_path 
    
        try:
            with open(path_to_open, "r") as file:
                data = yaml.safe_load(file) or {}
            return data
        except FileNotFoundError:
            print(f"Warning: Configuration file not found at '{path_to_open}'. Using default values.")
        
     

def crete_topics()->None:
    admin_client = KafkaAdminClient(
    bootstrap_servers="localhost:9092",
    client_id="topic_manager"
    )
    topics_config=get_topics_config(file_path="confige/kafka_topic_config.yaml")
    list_name_topic_config=["topic_name","num_partitions","replication_factor","retention_ms"]
    try:
        for key, value in topics_config.items():
            if not isinstance(value, dict):
                continue 
                
            if all(value.get(name_topic_config) is not None for name_topic_config in list_name_topic_config):
                
                kafka_topic_1 = kafka_topic(admin_client=admin_client, **value)
                kafka_topic_1.creat_topic()
                
    except Exception as e:  
        print(f"An unexpected error occurred during processing: {e}")
    finally:
        admin_client.close()

if __name__ == "__main__":
    crete_topics()