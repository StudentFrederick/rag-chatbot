import io
from pathlib import Path

from docx import Document as DocxDocument

from app.ingestion.parsers.base import BaseParser, ParseResult


class DocxParser(BaseParser):
    def _parse_doc(self, doc: DocxDocument, filename: str, file_size: int) -> ParseResult:
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]

        return ParseResult(
            content="\n\n".join(paragraphs),
            metadata={
                "filename": filename,
                "format": "docx",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        doc = DocxDocument(str(file_path))
        return self._parse_doc(doc, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        doc = DocxDocument(io.BytesIO(data))
        return self._parse_doc(doc, filename, len(data))
