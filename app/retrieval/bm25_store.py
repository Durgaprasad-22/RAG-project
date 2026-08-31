from rank_bm25 import BM25Okapi

from app.retrieval.retriever import SearchResult


class BM25Store:

    def __init__(self):

        self.chunks = []

        self.tokenized_documents = []

        self.bm25 = None

    def build(self, chunks):

        self.chunks = chunks

        self.tokenized_documents = [
            self._tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
    ):

        if self.bm25 is None:

            raise RuntimeError(
                "BM25 index has not been built."
            )

        query_tokens = self._tokenize(query)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            # Don't return zero-score documents.
            if score <= 0:
                continue

            chunk = self.chunks[index]

            results.append(
                SearchResult(
                    score=score,
                    text=chunk["text"],
                    metadata={
                        "chunk_id": chunk["chunk_id"],
                        **chunk["metadata"],
                    },
                )
            )

            if len(results) >= top_k:
                break

        return results

    @staticmethod
    def _tokenize(text: str):

        return text.lower().split()