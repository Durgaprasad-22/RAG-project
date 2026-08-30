import re

from app.ingestion.ids import create_chunk_id
from app.ingestion.models import DocumentChunk


class MarkdownChunker:

    def __init__(
        self,
        max_characters: int = 1000,
    ):
        self.max_characters = max_characters

    def chunk(self, document):

        title, sections = self._parse_document(
            document.text
        )

        chunks = []

        for section_title, section_text in sections:

            section_text = section_text.strip()

            if not section_text:
                continue

            contextual_text = self._build_contextual_text(
                title=title,
                section_title=section_title,
                section_text=section_text,
            )

            if len(contextual_text) <= self.max_characters:

                chunks.append(
                    {
                        "section_title": section_title,
                        "text": contextual_text,
                    }
                )

            else:

                sub_chunks = self._split_large_section(
                    contextual_text
                )

                for sub_chunk in sub_chunks:

                    chunks.append(
                        {
                            "section_title": section_title,
                            "text": sub_chunk,
                        }
                    )

        total_chunks = len(chunks)

        document_chunks = []

        for index, chunk in enumerate(chunks):

            chunk_id = create_chunk_id(
                document.document_id,
                index,
            )

            metadata = {
                **document.metadata,
                "title": title,
                "section_title": chunk["section_title"],
                "chunk_index": index,
                "total_chunks": total_chunks,
            }

            document_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    text=chunk["text"],
                    chunk_index=index,
                    total_chunks=total_chunks,
                    metadata=metadata,
                )
            )

        return document_chunks

    def _parse_document(self, text):

        lines = text.splitlines()

        document_title = "Untitled Document"

        sections = []

        current_section = None
        current_content = []

        for line in lines:

            stripped = line.strip()

            # H1 = document title
            if stripped.startswith("# ") and not stripped.startswith("## "):

                document_title = stripped[2:].strip()

                continue

            # H2 = section
            if stripped.startswith("## "):

                if current_section is not None:

                    sections.append(
                        (
                            current_section,
                            "\n".join(current_content),
                        )
                    )

                current_section = stripped[3:].strip()

                current_content = []

                continue

            current_content.append(line)

        # Save final section
        if current_section is not None:

            sections.append(
                (
                    current_section,
                    "\n".join(current_content),
                )
            )

        # --------------------------------------------------
        # FALLBACK
        # --------------------------------------------------

        if not sections:

            content = "\n".join(
                line
                for line in lines
                if not line.strip().startswith("# ")
            ).strip()

            if content:

                sections.append(
                    (
                        "General",
                        content,
                    )
                )

        return document_title, sections

    def _build_contextual_text(
        self,
        title,
        section_title,
        section_text,
    ):

        return (
            f"Document: {title}\n"
            f"Section: {section_title}\n\n"
            f"{section_text.strip()}"
        )

    def _split_large_section(
        self,
        text,
    ):

        paragraphs = re.split(
            r"\n\s*\n",
            text,
        )

        chunks = []

        current = ""

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if not current:

                current = paragraph

                continue

            candidate = (
                current
                + "\n\n"
                + paragraph
            )

            if len(candidate) <= self.max_characters:

                current = candidate

            else:

                chunks.append(current)

                current = paragraph

        if current:

            chunks.append(current)

        return chunks