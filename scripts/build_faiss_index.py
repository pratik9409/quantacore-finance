"""Build FAISS index from ingested documents."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from src.config import get_settings
from src.data.processors.filing_parser import FilingParser
from src.knowledge.vector_store import VectorStore


def main() -> None:
    """Build FAISS index from available PDF documents."""
    settings = get_settings()
    logger.info("Building FAISS index")

    vector_store = VectorStore(settings)
    parser = FilingParser()
    data_dir = settings.data_raw_dir

    if not data_dir.exists():
        logger.warning("No data directory found at {p}, creating empty index", p=data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = list(data_dir.rglob("*.pdf"))
    logger.info("Found {n} PDF files", n=len(pdf_files))

    total_chunks = 0
    for pdf_path in pdf_files:
        try:
            parsed = parser.parse(pdf_path)
            chunks = parser.chunk_text(parsed["full_text"])
            if chunks:
                vector_store.add_documents(
                    texts=chunks,
                    metadatas=[{"source": str(pdf_path), "page": i} for i in range(len(chunks))],
                )
                total_chunks += len(chunks)
                logger.info("Indexed {n} chunks from {f}", n=len(chunks), f=pdf_path.name)
        except Exception as exc:
            logger.warning("Failed to index {f}: {e}", f=pdf_path.name, e=exc)

    vector_store.save()
    logger.info("FAISS index built: {n} total chunks", n=total_chunks)


if __name__ == "__main__":
    main()
