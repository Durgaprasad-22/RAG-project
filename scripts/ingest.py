from pathlib import Path

from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import Chunker
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.vector_store import VectorStore


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    documents_dir = Path("data/documents")

    embedding_service = EmbeddingService(
        MODEL_NAME
    )

    chunker = Chunker(
        chunk_size=800,
        chunk_overlap=120,
    )

    vector_store = VectorStore()

    vector_store.create_collection()
    vector_store.create_payload_indexes()

    pipeline = IngestionPipeline(
        embedding_service=embedding_service,
        chunker=chunker,
        vector_store=vector_store,
    )

    files = list(
        documents_dir.rglob("*.md")
    )

    print(
        f"Found {len(files)} markdown files."
    )

    for file in files:
        pipeline.ingest_file(file)


if __name__ == "__main__":
    main()