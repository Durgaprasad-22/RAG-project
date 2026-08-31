from dataclasses import dataclass
from typing import Any

from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
)

from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.retrieval.reranker import Reranker


@dataclass
class SearchResult:

    score: float

    text: str

    metadata: dict[str, Any]

    rerank_score: float | None = None


class Retriever:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        reranker: Reranker | None = None,
    ):

        self.embedding_service = embedding_service

        self.vector_store = vector_store

        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        department: str | None = None,
    ):

        # --------------------------------------------
        # 1. Convert query into embedding
        # --------------------------------------------

        query_vector = self.embedding_service.embed(
            query
        )

        # --------------------------------------------
        # 2. Build metadata filter
        # --------------------------------------------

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

        # --------------------------------------------
        # 3. Dense retrieval from Qdrant
        # --------------------------------------------

        results = self.vector_store.client.query_points(
            collection_name=VectorStore.COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=candidate_k,
            with_payload=True,
        ).points

        # --------------------------------------------
        # 4. Convert Qdrant results
        #    into our SearchResult objects
        # --------------------------------------------

        candidates = [
            SearchResult(
                score=result.score,
                text=result.payload["text"],
                metadata=result.payload,
            )
            for result in results
        ]

        # --------------------------------------------
        # 5. If no reranker is configured,
        #    return vector results directly
        # --------------------------------------------

        if self.reranker is None:

            return candidates[:top_k]

        # --------------------------------------------
        # 6. Prepare documents for reranker
        # --------------------------------------------

        documents = [
            candidate.text
            for candidate in candidates
        ]

        # --------------------------------------------
        # 7. Rerank candidates
        # --------------------------------------------

        reranked = self.reranker.rerank(
            query=query,
            documents=documents,
        )

        # --------------------------------------------
        # 8. Convert reranker indexes back
        #    to SearchResult objects
        # --------------------------------------------

        final_results = []

        for candidate_index, rerank_score in reranked:

            candidate = candidates[candidate_index]

            candidate.rerank_score = rerank_score

            final_results.append(
                candidate
            )

        # --------------------------------------------
        # 9. Return only final top K
        # --------------------------------------------

        return final_results[:top_k]