from pathlib import Path

import pymupdf

from app.ingestion.parsers.base import BaseParser, ParseResult


class PdfParser(BaseParser):
    def _parse_doc(self, doc: pymupdf.Document, filename: str, file_size: int) -> ParseResult:
        pages = []
        for page in doc:
            text = page.get_text().strip()
            if text:
                pages.append(text)

        return ParseResult(
            content="\n\n".join(pages),
            metadata={
                "filename": filename,
                "format": "pdf",
                "file_size": file_size,
                "page_count": len(doc),
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        doc = pymupdf.open(str(file_path))
        result = self._parse_doc(doc, file_path.name, file_path.stat().st_size)
        doc.close()
        return result

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        doc = pymupdf.open(stream=data, filetype="pdf")
        result = self._parse_doc(doc, filename, len(data))
        doc.close()
        return result
