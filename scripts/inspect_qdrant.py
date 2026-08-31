from app.retrieval.vector_store import VectorStore


def main():

    vector_store = VectorStore()

    points = vector_store.client.scroll(
        collection_name=VectorStore.COLLECTION_NAME,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )[0]

    for point in points:

        print("=" * 80)

        print("ID:")
        print(point.id)

        print()

        print("PAYLOAD:")

        for key, value in point.payload.items():

            print(
                f"{key}: {value}"
            )


if __name__ == "__main__":
    main()