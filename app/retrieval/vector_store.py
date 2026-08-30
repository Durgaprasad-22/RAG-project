from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    PayloadSchemaType,
)





class VectorStore:

    COLLECTION_NAME = "enterprise_documents"
    VECTOR_SIZE = 384

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
    ):
        self.client = QdrantClient(
            host=host,
            port=port,
        )

    def create_collection(self):
        collections = self.client.get_collections()

        exists = any(
            collection.name == self.COLLECTION_NAME
            for collection in collections.collections
        )

        if not exists:
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )

    def upsert(
        self,
        points: list[PointStruct],
    ):
        self.client.upsert(
            collection_name=self.COLLECTION_NAME,
            points=points,
        )

    def create_payload_indexes(self):

        fields = {
            "document_id": PayloadSchemaType.KEYWORD,
            "document_type": PayloadSchemaType.KEYWORD,
            "source": PayloadSchemaType.KEYWORD,
            "department": PayloadSchemaType.KEYWORD,
        }

        for field_name, field_type in fields.items():

            self.client.create_payload_index(
                collection_name=self.COLLECTION_NAME,
                field_name=field_name,
                field_schema=field_type,
            )

    def recreate_collection(self):

        self.client.delete_collection(
            collection_name=self.COLLECTION_NAME
        )

        self.create_collection()

        self.create_payload_indexes()