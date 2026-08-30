from dataclasses import dataclass
from typing import Any

from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.vector_store import VectorStore


@dataclass
class SearchResult:
    score: float
    text: str
    metadata: dict[str, Any]


class Retriever:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 5,
        department: str | None = None,
    ) -> list[SearchResult]:

        query_vector = self.embedding_service.embed(
            query
        )

        query_filter = None

        if department:

            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="department",
                        match=MatchValue(
                            value=department
                        ),
                    )
                ]
            )

        results = self.vector_store.client.query_points(
            collection_name=VectorStore.COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        ).points

        return [
            SearchResult(
                score=result.score,
                text=result.payload["text"],
                metadata=result.payload,
            )
            for result in results
        ]