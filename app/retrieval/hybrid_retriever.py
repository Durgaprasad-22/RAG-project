from app.retrieval.retriever import SearchResult
from app.retrieval.retriever import Retriever
from app.retrieval.bm25_store import BM25Store
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import Reranker


class HybridRetriever:

    def __init__(
        self,
        dense_retriever: Retriever,
        bm25_store: BM25Store,
        fusion: ReciprocalRankFusion,
        reranker: Reranker,
    ):

        self.dense_retriever = dense_retriever

        self.bm25_store = bm25_store

        self.fusion = fusion

        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        department: str | None = None,
    ) -> list[SearchResult]:

        # --------------------------------------------------
        # 1. Dense retrieval
        # --------------------------------------------------

        dense_results = self.dense_retriever.search(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            department=department,
        )

        # --------------------------------------------------
        # 2. BM25 retrieval
        # --------------------------------------------------

        bm25_results = self.bm25_store.search(
            query=query,
            top_k=candidate_k,
        )

        # --------------------------------------------------
        # 3. RRF fusion
        # --------------------------------------------------

        fused_results = self.fusion.fuse(
            [
                dense_results,
                bm25_results,
            ],
            top_k=candidate_k,
        )

        # --------------------------------------------------
        # 4. Rerank fused candidates
        # --------------------------------------------------

        documents = [
            result.text
            for result in fused_results
        ]

        reranked = self.reranker.rerank(
            query=query,
            documents=documents,
        )

        # --------------------------------------------------
        # 5. Convert reranker indexes
        #    back to SearchResult objects
        # --------------------------------------------------

        final_results = []

        for candidate_index, rerank_score in reranked:

            candidate = fused_results[
                candidate_index
            ]

            candidate.rerank_score = (
                rerank_score
            )

            final_results.append(
                candidate
            )

        # --------------------------------------------------
        # 6. Final top K
        # --------------------------------------------------

        return final_results[:top_k]