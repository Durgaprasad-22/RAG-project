from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def main():

    embedding_service = EmbeddingService(
        MODEL_NAME
    )

    vector_store = VectorStore()

    reranker = Reranker(
        RERANKER_MODEL
    )

    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker=reranker,
    )

    query = "Who approves production database access?"

    results = retriever.search(
        query=query,
        candidate_k=10,
        top_k=5,
    )

    print("\nQUERY:")
    print(query)

    print("\nRERANKED RESULTS:\n")

    for index, result in enumerate(
        results,
        start=1,
    ):

        print("=" * 80)

        print(
            f"Rank: {index}"
        )

        print(
            f"Vector score: {result.score:.4f}"
        )

        print(
            f"Rerank score: {result.rerank_score:.4f}"
        )

        print(
            f"Source: "
            f"{result.metadata.get('source')}"
        )

        print(
            f"Section: "
            f"{result.metadata.get('section_title')}"
        )

        print("\nText:")
        print(result.text)


if __name__ == "__main__":
    main()