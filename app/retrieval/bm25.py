from rank_bm25 import BM25Okapi


class BM25Index:

    def __init__(self):

        self.documents = []

        self.tokenized_documents = []

        self.bm25 = None

    def add_documents(self, documents):

        self.documents = documents

        self.tokenized_documents = [
            self.tokenize(document)
            for document in documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    @staticmethod
    def tokenize(text):

        return text.lower().split()

    def search(
        self,
        query,
        top_k=10,
    ):

        if self.bm25 is None:

            raise RuntimeError(
                "BM25 index has not been built."
            )

        query_tokens = self.tokenize(query)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            (
                index,
                float(scores[index]),
            )
            for index in ranked_indices[:top_k]
        ]