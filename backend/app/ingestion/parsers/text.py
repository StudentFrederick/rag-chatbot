from pathlib import Path

from app.ingestion.parsers.base import BaseParser, ParseResult


class TextParser(BaseParser):
    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return ParseResult(
            content=content,
            metadata={
                "filename": file_path.name,
                "format": "txt",
                "file_size": file_path.stat().st_size,
            },
        )

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return ParseResult(
            content=content,
            metadata={
                "filename": filename,
                "format": "txt",
                "file_size": len(data),
            },
        )
