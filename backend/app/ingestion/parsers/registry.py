from typing import Optional

from app.ingestion.parsers.base import BaseParser
from app.ingestion.parsers.docx import DocxParser
from app.ingestion.parsers.html import HtmlParser
from app.ingestion.parsers.markdown import MarkdownParser
from app.ingestion.parsers.pdf import PdfParser
from app.ingestion.parsers.text import TextParser

PARSER_MAP: dict[str, BaseParser] = {
    ".txt": TextParser(),
    ".md": MarkdownParser(),
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".html": HtmlParser(),
    ".htm": HtmlParser(),
}


def get_parser(extension: str) -> Optional[BaseParser]:
    return PARSER_MAP.get(extension.lower())
