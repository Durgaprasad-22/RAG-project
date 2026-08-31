from app.retrieval.bm25 import BM25Index


def main():

    documents = [
        (
            "Production Database Access Policy "
            "Manager approval Security team approval "
            "business justification"
        ),
        (
            "Employee Reimbursement Policy "
            "Reimbursement requests require manager approval "
            "additional finance approval"
        ),
        (
            "Code Review Policy "
            "Developers must not approve their own pull requests "
            "required approvals before merging"
        ),
        (
            "Password Policy "
            "Passwords must never be shared with other employees"
        ),
        (
            "API Error Reference "
            "API-7421 authentication failure"
        ),
    ]

    bm25_index = BM25Index()

    bm25_index.add_documents(documents)

    queries = [
        "manager approval",
        "API-7421",
        "password shared",
        "pull request approval",
    ]

    for query in queries:

        print()
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = bm25_index.search(
            query,
            top_k=3,
        )

        for rank, (
            document_index,
            score,
        ) in enumerate(
            results,
            start=1,
        ):

            print(
                f"{rank}. "
                f"score={score:.4f} | "
                f"{documents[document_index]}"
            )


if __name__ == "__main__":
    main()