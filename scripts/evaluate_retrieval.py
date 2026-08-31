import json

from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def load_dataset():

    with open(
        "evaluation/retrieval_dataset.json",
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def is_correct(result, expected):

    source_matches = (
        result.metadata.get("source")
        == expected["expected_source"]
    )

    section_matches = (
        result.metadata.get("section_title")
        == expected["expected_section"]
    )

    return source_matches and section_matches


def reciprocal_rank(results, expected):

    for rank, result in enumerate(
        results,
        start=1,
    ):

        if is_correct(result, expected):

            return 1 / rank

    return 0.0


def hit_at_k(results, expected, k):

    top_results = results[:k]

    return any(
        is_correct(result, expected)
        for result in top_results
    )


def evaluate(
    retriever,
    dataset,
    use_reranker,
):

    hit1 = 0
    hit3 = 0
    hit5 = 0
    reciprocal_ranks = []

    mode = "RERANK" if use_reranker else "DENSE"

    print()
    print("=" * 80)
    print(f"{mode} RESULTS")
    print("=" * 80)

    for item in dataset:

        results = retriever.search(
            query=item["question"],
            candidate_k=20,
            top_k=5,
        )

        rank_found = None

        for rank, result in enumerate(
            results,
            start=1,
        ):

            if is_correct(
                result,
                item,
            ):

                rank_found = rank
                break

        if rank_found == 1:
            hit1 += 1

        if rank_found is not None and rank_found <= 3:
            hit3 += 1

        if rank_found is not None and rank_found <= 5:
            hit5 += 1

        if rank_found is not None:
            reciprocal_ranks.append(
                1 / rank_found
            )
        else:
            reciprocal_ranks.append(0.0)

        status = (
            f"rank={rank_found}"
            if rank_found
            else "NOT FOUND"
        )

        print(
            f"{mode:6} | "
            f"{status:12} | "
            f"{item['question']}"
        )

    total = len(dataset)

    return {
        "hit@1": hit1 / total,
        "hit@3": hit3 / total,
        "hit@5": hit5 / total,
        "mrr": sum(reciprocal_ranks) / total,
    }


def print_metrics(name, metrics):

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    print(
        f"Hit@1 : {metrics['hit@1']:.3f}"
    )

    print(
        f"Hit@3 : {metrics['hit@3']:.3f}"
    )

    print(
        f"Hit@5 : {metrics['hit@5']:.3f}"
    )

    print(
        f"MRR   : {metrics['mrr']:.3f}"
    )


def main():

    dataset = load_dataset()

    embedding_service = EmbeddingService(
        EMBEDDING_MODEL
    )

    vector_store = VectorStore()

    # --------------------------------------------
    # Dense retrieval
    # --------------------------------------------

    dense_retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker=None,
    )

    dense_metrics = evaluate(
        dense_retriever,
        dataset,
        use_reranker=False,
    )

    # --------------------------------------------
    # Dense + reranker
    # --------------------------------------------

    reranker = Reranker(
        RERANKER_MODEL
    )

    reranked_retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker=reranker,
    )

    reranked_metrics = evaluate(
        reranked_retriever,
        dataset,
        use_reranker=True,
    )

    # --------------------------------------------
    # Results
    # --------------------------------------------

    print_metrics(
        "DENSE RETRIEVAL",
        dense_metrics,
    )

    print_metrics(
        "DENSE + RERANKER",
        reranked_metrics,
    )


if __name__ == "__main__":
    main()