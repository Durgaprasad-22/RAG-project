import hashlib
import uuid


def create_document_id(source: str) -> str:
    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()


def create_chunk_id(
    document_id: str,
    chunk_index: int,
) -> str:

    value = f"{document_id}:{chunk_index}"

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            value,
        )
    )