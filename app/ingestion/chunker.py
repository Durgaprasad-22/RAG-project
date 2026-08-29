from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.ids import create_chunk_id
from app.ingestion.models import DocumentChunk


class Chunker:

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, document) -> list[DocumentChunk]:

        texts = self.splitter.split_text(
            document.text
        )

        total_chunks = len(texts)

        chunks = []

        for index, text in enumerate(texts):

            chunk_id = create_chunk_id(
                document.document_id,
                index,
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    text=text,
                    chunk_index=index,
                    total_chunks=total_chunks,
                    metadata={
                        **document.metadata,
                        "title": document.title,
                        "chunk_index": index,
                        "total_chunks": total_chunks,
                    },
                )
            )

        return chunks