from app.retrieval.vector_store import VectorStore
from app.retrieval.retriever import Retriever
from app.retrieval.chunk_repository import ChunkRepository
from app.retrieval.bm25_store import BM25Store
from app.retrieval.fusion import ReciprocalRankFusion

from app.embeddings.embedding_service import EmbeddingService


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    query = "Who approves employee reimbursement?"

    # --------------------------------------------------
    # 1. Initialize Dense Retrieval
    # --------------------------------------------------

    vector_store = VectorStore()

    embedding_service = EmbeddingService(
        MODEL_NAME
    )

    retriever = Retriever(
        embedding_service,
        vector_store,
    )

    # --------------------------------------------------
    # 2. Dense Retrieval
    # --------------------------------------------------

    dense_results = retriever.search(
        query=query,
        top_k=20,
    )

    # --------------------------------------------------
    # 3. Load the same chunks used by Qdrant
    # --------------------------------------------------

    repository = ChunkRepository(
        vector_store
    )

    chunks = repository.get_all_chunks()

    print(
        f"\nLoaded {len(chunks)} chunks for BM25."
    )

    # --------------------------------------------------
    # 4. Build BM25
    # --------------------------------------------------

    bm25 = BM25Store()

    bm25.build(chunks)

    # --------------------------------------------------
    # 5. BM25 Retrieval
    # --------------------------------------------------

    bm25_results = bm25.search(
        query=query,
        top_k=5,
    )

    # --------------------------------------------------
    # 6. Print Dense Results
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("DENSE RESULTS")
    print("=" * 80)

    for rank, result in enumerate(
        dense_results,
        start=1,
    ):

        print(
            f"{rank}. "
            f"{result.metadata['chunk_id']} | "
            f"score={result.score:.4f} | "
            f"section={result.metadata.get('section_title')}"
        )

    # --------------------------------------------------
    # 7. Print BM25 Results
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("BM25 RESULTS")
    print("=" * 80)

    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):

        print(
            f"{rank}. "
            f"{result.metadata['chunk_id']} | "
            f"score={result.score:.4f} | "
            f"section={result.metadata.get('section_title')}"
        )

    # --------------------------------------------------
    # 8. RRF Fusion
    # --------------------------------------------------

    fusion = ReciprocalRankFusion(
        k=60
    )

    fused_results = fusion.fuse(
        [
            dense_results,
            bm25_results,
        ],
        top_k=20,
    )

    # --------------------------------------------------
    # 9. Print RRF Results
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("RRF FUSED RESULTS")
    print("=" * 80)

    for rank, result in enumerate(
        fused_results,
        start=1,
    ):

        print()
        print(
            f"Rank: {rank}"
        )

        print(
            f"Chunk ID: "
            f"{result.metadata['chunk_id']}"
        )

        print(
            f"Fusion score: "
            f"{result.metadata.get('fusion_score', 0.0):.6f}"
        )

        print(
            f"Original score: "
            f"{result.score:.4f}"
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