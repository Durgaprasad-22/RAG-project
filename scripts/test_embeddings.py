from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    model = SentenceTransformer(MODEL_NAME)

    query = "What is the timings of cafteria ?"

    sentences = [
        "What is the process for getting access to the production database?",
        "Employees receive 20 days of annual leave.",
        "How do I connect to the production database?",
        "The cafeteria is open from 12 PM to 2 PM.",
    ]

    query_vector = model.encode(query)

    for sentence in sentences:
        sentence_vector = model.encode(sentence)

        score = cosine_similarity(
            query_vector,
            sentence_vector
        )

        print(f"{score:.4f} | {sentence}")


if __name__ == "__main__":
    main()