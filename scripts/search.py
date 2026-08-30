from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    embedding_service = EmbeddingService(
        MODEL_NAME
    )

    vector_store = VectorStore()

    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    query = "What is the merge policy ?"

    results = retriever.search(
        query=query,
        top_k=5,
    )

    print("\nQUERY:")
    print(query)

    print("\nRESULTS:\n")

    for index, result in enumerate(results, start=1):

        print("=" * 80)

        print(
            f"Rank: {index}"
        )

        print(
            f"Score: {result.score:.4f}"
        )

        print(
            f"Source: {result.metadata.get('source')}"
        )

        print(
            f"Chunk: {result.metadata.get('chunk_index')}"
        )

        print("\nText:")
        print(result.text)


if __name__ == "__main__":
    main()