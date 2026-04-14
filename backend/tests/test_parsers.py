import io
import tempfile
from pathlib import Path

from app.ingestion.parsers.text import TextParser
from app.ingestion.parsers.markdown import MarkdownParser
from app.ingestion.parsers.pdf import PdfParser
from app.ingestion.parsers.html import HtmlParser
from app.ingestion.parsers.registry import get_parser


class TestTextParser:
    def test_parse_file(self):
        parser = TextParser()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello, this is test content.\nSecond line.")
            f.flush()
            result = parser.parse(Path(f.name))

        assert result.content == "Hello, this is test content.\nSecond line."
        assert result.metadata["format"] == "txt"

    def test_parse_bytes(self):
        parser = TextParser()
        data = b"Byte content here."
        result = parser.parse_bytes(data, "test.txt")

        assert result.content == "Byte content here."
        assert result.metadata["filename"] == "test.txt"


class TestMarkdownParser:
    def test_parse_extracts_headings(self):
        parser = MarkdownParser()
        content = b"# Title\n\nSome text.\n\n## Section 1\n\nMore text."
        result = parser.parse_bytes(content, "readme.md")

        assert "Title" in result.content
        assert "Some text." in result.content
        assert result.metadata["format"] == "md"
        assert "Title" in result.metadata["headings"]
        assert "Section 1" in result.metadata["headings"]


class TestPdfParser:
    def test_parse_bytes(self):
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test PDF content on page 1.")
        pdf_bytes = doc.tobytes()
        doc.close()

        parser = PdfParser()
        result = parser.parse_bytes(pdf_bytes, "test.pdf")

        assert "Test PDF content on page 1." in result.content
        assert result.metadata["format"] == "pdf"
        assert result.metadata["page_count"] == 1


class TestDocxParser:
    def test_parse_bytes(self):
        from docx import Document as DocxDocument
        from app.ingestion.parsers.docx import DocxParser

        doc = DocxDocument()
        doc.add_heading("Test Heading", level=1)
        doc.add_paragraph("This is test paragraph content.")
        buf = io.BytesIO()
        doc.save(buf)
        docx_bytes = buf.getvalue()

        parser = DocxParser()
        result = parser.parse_bytes(docx_bytes, "test.docx")

        assert "Test Heading" in result.content
        assert "This is test paragraph content." in result.content
        assert result.metadata["format"] == "docx"


class TestHtmlParser:
    def test_parse_bytes(self):
        html = b"<html><body><h1>Title</h1><p>Paragraph text.</p><script>ignore();</script></body></html>"
        parser = HtmlParser()
        result = parser.parse_bytes(html, "page.html")

        assert "Title" in result.content
        assert "Paragraph text." in result.content
        assert "ignore();" not in result.content
        assert result.metadata["format"] == "html"


class TestParserRegistry:
    def test_known_extensions(self):
        assert get_parser(".txt") is not None
        assert get_parser(".md") is not None
        assert get_parser(".pdf") is not None
        assert get_parser(".docx") is not None
        assert get_parser(".html") is not None
        assert get_parser(".htm") is not None

    def test_unknown_extension(self):
        assert get_parser(".xyz") is None

    def test_case_insensitive(self):
        assert get_parser(".TXT") is not None
        assert get_parser(".PDF") is not None
