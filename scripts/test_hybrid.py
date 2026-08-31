from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.retrieval.retriever import Retriever
from app.retrieval.chunk_repository import ChunkRepository
from app.retrieval.bm25_store import BM25Store
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import Reranker
from app.retrieval.hybrid_retriever import HybridRetriever


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    query = "Who approves employee reimbursement?"

    # --------------------------------------------------
    # Infrastructure
    # --------------------------------------------------

    vector_store = VectorStore()

    embedding_service = EmbeddingService(
        MODEL_NAME
    )

    # --------------------------------------------------
    # Dense retriever
    # --------------------------------------------------

    dense_retriever = Retriever(
        embedding_service,
        vector_store,
    )

    # --------------------------------------------------
    # BM25
    # --------------------------------------------------

    repository = ChunkRepository(
        vector_store
    )

    chunks = repository.get_all_chunks()

    bm25_store = BM25Store()

    bm25_store.build(
        chunks
    )

    # --------------------------------------------------
    # Fusion
    # --------------------------------------------------

    fusion = ReciprocalRankFusion(
        k=60
    )

    # --------------------------------------------------
    # Reranker
    # --------------------------------------------------

    reranker = Reranker()

    # --------------------------------------------------
    # Hybrid Retriever
    # --------------------------------------------------

    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_store=bm25_store,
        fusion=fusion,
        reranker=reranker,
    )

    # --------------------------------------------------
    # Search
    # --------------------------------------------------

    results = hybrid_retriever.search(
        query=query,
        top_k=5,
        candidate_k=20,
    )

    # --------------------------------------------------
    # Display
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("HYBRID + RERANKER")
    print("=" * 80)

    for rank, result in enumerate(
        results,
        start=1,
    ):

        print()
        print(
            f"Rank: {rank}"
        )

        print(
            f"Vector score: "
            f"{result.score:.4f}"
        )

        print(
            f"RRF score: "
            f"{result.metadata.get('fusion_score', 0.0):.6f}"
        )

        print(
            f"Rerank score: "
            f"{result.rerank_score:.4f}"
        )

        print(
            f"Section: "
            f"{result.metadata.get('section_title')}"
        )

        print(
            f"Source: "
            f"{result.metadata.get('source')}"
        )

        print(
            f"Text:\n"
            f"{result.text}"
        )


if __name__ == "__main__":
    main()