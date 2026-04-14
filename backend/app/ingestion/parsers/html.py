from pathlib import Path

from bs4 import BeautifulSoup

from app.ingestion.parsers.base import BaseParser, ParseResult


class HtmlParser(BaseParser):
    REMOVE_TAGS = ["script", "style", "nav", "footer", "header"]

    def _parse_html(self, html: str, filename: str, file_size: int) -> ParseResult:
        soup = BeautifulSoup(html, "lxml")

        for tag in self.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()

        headings = [h.get_text(strip=True) for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])]
        text = soup.get_text(separator="\n", strip=True)

        return ParseResult(
            content=text,
            metadata={
                "filename": filename,
                "format": "html",
                "file_size": file_size,
                "headings": headings,
            },
        )

    def parse(self, file_path: Path) -> ParseResult:
        content = file_path.read_text(encoding="utf-8")
        return self._parse_html(content, file_path.name, file_path.stat().st_size)

    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        content = data.decode("utf-8")
        return self._parse_html(content, filename, len(data))
