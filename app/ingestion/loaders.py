from pathlib import Path

from app.ingestion.models import Document
from app.ingestion.ids import create_document_id


def load_markdown(path: Path) -> Document:

    text = path.read_text(
        encoding="utf-8"
    )

    source = str(path)

    document_id = create_document_id(
        source
    )

    title = (
        path.stem
        .replace("-", " ")
        .title()
    )

    department = (
        path.parent.name
    )

    metadata = {
        "file_name": path.name,
        "source": source,
        "document_type": "markdown",
        "department": department,
    }

    return Document(
        document_id=document_id,
        source=source,
        file_name=path.name,
        document_type="markdown",
        title=title,
        text=text,
        metadata=metadata,
    )