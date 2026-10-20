from kafka import KafkaAdminClient
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError


class kafka_topic:
    def __init__(self,admin_client,topic_name
                 ,num_partitions=3,replication_factor = 2 ,
                 retention_ms = "604800000"
                 ):
        self.topic_name=topic_name
        self.num_partitions=num_partitions
        self.replication_factor=replication_factor
        self.topic_configs=topic_configs = {"retention.ms": retention_ms}
        self.admin_client=admin_client
    def creat_topic(self):
        if self.topic_name is  None:
            return

        new_topic = NewTopic(
                name=self.topic_name,
                num_partitions=self.num_partitions,
                replication_factor=self.replication_factor,
                 topic_configs=self.topic_configs
                
        )
        try:
            self.admin_client.create_topics(new_topics=[new_topic], validate_only=False)
            print(f"Topic '{self.topic_name}' created successfully.")
        except TopicAlreadyExistsError:
            print(f"Topic '{self.topic_name}' already exists.")
        


        