import re
from pathlib import Path

from app.ingestion.parsers.base import BaseParser, ParseResult


class MarkdownParser(BaseParser):
    def _extract_headings(self, content: str) -> list[str]:
        return [match.group(1).strip() for match in re.finditer(r"^#{1,6}\s+(.+)$", content, re.MULTILINE)]

    def _parse_content(self, content: str, filename: str, file_size: int) -> ParseResult:
        headings = self._extract_headings(content)
        return ParseResult(
            content=content,
            metadata={
                "filename": filename,
                "format": "md",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return self._parse_content(content, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return self._parse_content(content, filename, len(data))
