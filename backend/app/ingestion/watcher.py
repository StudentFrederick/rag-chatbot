import asyncio
import logging
from pathlib import Path

from app.config import settings
from app.database import async_session
from app.ingestion.pipeline import ingest_document_file

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".html", ".htm"}

_processed_files = {}


async def _scan_directory(directory):
    if not directory.exists():
        logger.warning(f"Watch directory does not exist: {directory}")
        return

    for file_path in directory.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        mtime = file_path.stat().st_mtime
        key = str(file_path)

        if key in _processed_files and _processed_files[key] >= mtime:
            continue

        logger.info(f"Ingesting: {file_path.name}")
        try:
            async with async_session() as session:
                await ingest_document_file(session, file_path)
            _processed_files[key] = mtime
            logger.info(f"Successfully ingested: {file_path.name}")
        except Exception as e:
            logger.error(f"Failed to ingest {file_path.name}: {e}")
            _processed_files[key] = mtime  # don't retry on every scan


async def watch_directory():
    directory = Path(settings.watch_directory)
    interval = settings.watch_interval
    logger.info(f"Watching directory: {directory} (interval: {interval}s)")

    while True:
        await _scan_directory(directory)
        await asyncio.sleep(interval)
