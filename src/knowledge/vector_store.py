"""QuantaCore Knowledge Layer — FAISS Vector Store.

Wraps FAISS with sentence-transformers embeddings for document-level
semantic search.  Supports add, search, save, and load operations.
"""

from __future__ import annotations

__all__ = ["VectorStore"]

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings

# Default embedding model — produces 384-dim vectors
_DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384


class VectorStore:
    """FAISS-backed vector store with sentence-transformer embeddings.

    Args:
        settings: Application settings.
        embed_model_name: HuggingFace sentence-transformer model ID.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embed_model_name: str = _DEFAULT_EMBED_MODEL,
    ) -> None:
        self._settings = settings or get_settings()
        self._embed_model_name = embed_model_name
        self._model: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[dict[str, Any]] = []
        self._dim = _EMBEDDING_DIM

    def _ensure_model(self) -> SentenceTransformer:
        """Lazy-load the embedding model.

        Returns:
            The loaded SentenceTransformer model.
        """
        if self._model is None:
            logger.info("Loading embedding model: {m}", m=self._embed_model_name)
            self._model = SentenceTransformer(self._embed_model_name)
            self._dim = self._model.get_sentence_embedding_dimension()  # type: ignore[assignment]
        return self._model

    def _ensure_index(self) -> faiss.IndexFlatIP:
        """Lazy-initialise the FAISS index.

        Returns:
            The FAISS inner-product index.
        """
        if self._index is None:
            self._ensure_model()
            self._index = faiss.IndexFlatIP(self._dim)
            logger.info("Initialised FAISS index (dim={d})", d=self._dim)
        return self._index

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> int:
        """Embed and add documents to the index.

        Args:
            texts: List of document text chunks.
            metadatas: Optional per-document metadata dicts.

        Returns:
            Number of documents added.
        """
        if not texts:
            return 0

        model = self._ensure_model()
        index = self._ensure_index()

        embeddings = model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings_np = np.array(embeddings, dtype=np.float32)

        index.add(embeddings_np)

        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas and i < len(metadatas) else {}
            self._documents.append({"text": text, "metadata": meta})

        logger.info(
            "Added {n} documents to vector store (total: {t})", n=len(texts), t=len(self._documents)
        )
        return len(texts)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for the most similar documents.

        Args:
            query: Search query string.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: text, metadata, score.
        """
        model = self._ensure_model()
        index = self._ensure_index()

        if index.ntotal == 0:
            logger.warning("Vector store is empty — returning no results")
            return []

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
        )
        query_np = np.array(query_embedding, dtype=np.float32)

        k = min(top_k, index.ntotal)
        scores, indices = index.search(query_np, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(self._documents):
                continue
            doc = self._documents[idx]
            results.append(
                {
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "score": float(score),
                }
            )

        logger.debug(
            "Vector search returned {n} results for query: {q}", n=len(results), q=query[:60]
        )
        return results

    def save(self, path: Path | str | None = None) -> None:
        """Persist the FAISS index and document metadata to disk.

        Args:
            path: Directory path. Defaults to settings.faiss_index_path.
        """
        save_dir = Path(path) if path else self._settings.faiss_index_path
        save_dir.mkdir(parents=True, exist_ok=True)

        index = self._ensure_index()
        faiss.write_index(index, str(save_dir / "index.faiss"))

        with open(save_dir / "documents.pkl", "wb") as f:
            pickle.dump(self._documents, f)

        meta = {
            "dim": self._dim,
            "model": self._embed_model_name,
            "n_documents": len(self._documents),
        }
        with open(save_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Saved vector store to {p} ({n} docs)", p=save_dir, n=len(self._documents))

    def load(self, path: Path | str | None = None) -> None:
        """Load a persisted FAISS index and metadata from disk.

        Args:
            path: Directory path. Defaults to settings.faiss_index_path.

        Raises:
            FileNotFoundError: If the index files do not exist.
        """
        load_dir = Path(path) if path else self._settings.faiss_index_path
        index_path = load_dir / "index.faiss"
        docs_path = load_dir / "documents.pkl"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")

        self._index = faiss.read_index(str(index_path))

        if docs_path.exists():
            with open(docs_path, "rb") as f:
                self._documents = pickle.load(f)

        if (load_dir / "meta.json").exists():
            with open(load_dir / "meta.json") as f:
                meta = json.load(f)
                self._dim = meta.get("dim", _EMBEDDING_DIM)

        self._ensure_model()
        logger.info("Loaded vector store from {p} ({n} docs)", p=load_dir, n=len(self._documents))

    @property
    def total_documents(self) -> int:
        """Return the number of documents in the store."""
        return len(self._documents)

    @property
    def index_size(self) -> int:
        """Return the number of vectors in the FAISS index."""
        if self._index is None:
            return 0
        return self._index.ntotal
