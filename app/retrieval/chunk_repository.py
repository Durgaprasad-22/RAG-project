class ChunkRepository:

    def __init__(self, vector_store):

        self.vector_store = vector_store

    def get_all_chunks(self):

        points = []

        offset = None

        while True:

            batch, offset = (
                self.vector_store.client.scroll(
                    collection_name=self.vector_store.COLLECTION_NAME,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )

            points.extend(batch)

            if offset is None:

                break

        chunks = []

        for point in points:

            payload = point.payload

            chunks.append(
                {
                    "chunk_id": payload["chunk_id"],
                    "text": payload["text"],
                    "metadata": {
                        key: value
                        for key, value in payload.items()
                        if key not in {
                            "chunk_id",
                            "text",
                        }
                    },
                }
            )

        return chunks