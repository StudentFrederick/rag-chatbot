from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    metadata: Optional[dict] = None,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    splits = splitter.split_text(text)

    return [
        {
            "content": split,
            "chunk_index": i,
            "metadata": metadata or {},
        }
        for i, split in enumerate(splits)
    ]
