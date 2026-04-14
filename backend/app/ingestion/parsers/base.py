from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParseResult:
    content: str
    metadata: dict = field(default_factory=dict)


class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: Path) -> ParseResult:
        """Parse a file and return its text content and metadata."""
        ...

    @abstractmethod
    def parse_bytes(self, data: bytes, filename: str) -> ParseResult:
        """Parse file content from bytes (for uploads)."""
        ...
