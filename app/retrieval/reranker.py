from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ):
        self.model = CrossEncoder(
            model_name
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
    ):

        pairs = [
            [query, document]
            for document in documents
        ]

        scores = self.model.predict(
            pairs
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        return [
            (
                index,
                float(scores[index]),
            )
            for index in ranked_indices
        ]