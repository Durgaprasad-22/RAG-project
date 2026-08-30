from pathlib import Path

from qdrant_client.models import PointStruct

from app.embeddings.embedding_service import EmbeddingService
#from app.ingestion.chunker import Chunker
from app.ingestion.loaders import load_markdown
from app.ingestion.chunker import MarkdownChunker
from app.retrieval.vector_store import VectorStore


class IngestionPipeline:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        chunker: MarkdownChunker,
        vector_store: VectorStore,
    ):
        self.embedding_service = embedding_service
        self.chunker = chunker
        self.vector_store = vector_store

    def ingest_file(self, path: Path):

        print(f"\nProcessing: {path}")

        # 1. Load document
        document = load_markdown(path)

        print(f"Document ID: {document.document_id}")

        # 2. Chunk document
        chunks = self.chunker.chunk(document)

        print(f"Chunks created: {len(chunks)}")

        # 3. Extract chunk text
        texts = [
            chunk.text
            for chunk in chunks
        ]

        # 4. Generate embeddings
        vectors = self.embedding_service.embed_batch(texts)

        print(f"Embeddings created: {len(vectors)}")

        # 5. Create Qdrant points
        points = []

        for chunk, vector in zip(chunks, vectors):

            payload = {
                "text": chunk.text,
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
                **chunk.metadata,
            }

            point = PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=payload,
            )

            points.append(point)

        # 6. Store in Qdrant

        if points:

            self.vector_store.upsert(points)

            print(
                f"Stored {len(points)} points in Qdrant"
            )

        else:

            print(
                "No chunks generated. "
                "Skipping Qdrant upsert."
            )