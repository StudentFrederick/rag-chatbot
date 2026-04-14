from app.ingestion.chunker import chunk_text


class TestChunker:
    def test_short_text_single_chunk(self):
        chunks = chunk_text("Short text.", chunk_size=800, chunk_overlap=100)
        assert len(chunks) == 1
        assert chunks[0]["content"] == "Short text."
        assert chunks[0]["chunk_index"] == 0

    def test_long_text_multiple_chunks(self):
        long_text = "This is a sentence. " * 200  # ~4000 chars
        chunks = chunk_text(long_text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 1
        for i, chunk in enumerate(chunks):
            assert chunk["chunk_index"] == i
            assert len(chunk["content"]) > 0

    def test_preserves_heading_metadata(self):
        text = "# Heading\n\nContent under heading."
        metadata = {"headings": ["Heading"]}
        chunks = chunk_text(text, chunk_size=800, chunk_overlap=100, metadata=metadata)
        assert chunks[0]["metadata"] == metadata
