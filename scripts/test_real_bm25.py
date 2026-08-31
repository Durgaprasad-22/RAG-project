from app.retrieval.vector_store import VectorStore
from app.retrieval.chunk_repository import ChunkRepository
from app.retrieval.bm25_store import BM25Store


def main():

    vector_store = VectorStore()

    repository = ChunkRepository(
        vector_store
    )

    chunks = repository.get_all_chunks()

    print(
        f"Loaded {len(chunks)} chunks."
    )

    bm25 = BM25Store()

    bm25.build(chunks)

    queries = [
        "Who approves employee reimbursement?",
        "API-7421",
        "Can production database credentials be shared?",
        "pull request approval",
        "principle of least privilege",
    ]

    for query in queries:

        print()
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = bm25.search(
            query,
            top_k=5,
        )

        for rank, result in enumerate(
            results,
            start=1,
        ):

            print()
            print(
                f"Rank: {rank}"
            )

            print(
                f"BM25 score: "
                f"{result['score']:.4f}"
            )

            print(
                f"Chunk ID: "
                f"{result['chunk_id']}"
            )

            print(
                f"Source: "
                f"{result['metadata'].get('source')}"
            )

            print(
                f"Section: "
                f"{result['metadata'].get('section_title')}"
            )

            print(
                f"Text:\n"
                f"{result['text']}"
            )


if __name__ == "__main__":
    main()