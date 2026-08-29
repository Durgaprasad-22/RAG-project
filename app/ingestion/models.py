from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    document_id: str
    source: str
    file_name: str
    document_type: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any] = field(default_factory=dict)