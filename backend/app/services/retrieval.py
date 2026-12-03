import json
import logging
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.core.config import Settings

logger = logging.getLogger(__name__)


class RetrievalService:
    """Loads the persisted ChromaDB vector store and embedding model once at startup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder: SentenceTransformer | None = None
        self.client: chromadb.PersistentClient | None = None
        self.collection = None
        self.collection_name = settings.collection_name
        self.embedding_model = settings.embedding_model
        self.top_k = settings.top_k

    def load(self) -> None:
        store_path: Path = self.settings.vector_store_path
        if not store_path.exists():
            raise FileNotFoundError(
                f"Vector store directory not found at '{store_path}'. "
                "Copy data/vector_store from your Phase 2 notebook first."
            )

        # Sync model/collection names with Phase 2 config.json if present
        config_file = store_path / "config.json"
        if config_file.exists():
            saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
            self.collection_name = saved_cfg.get("collection_name", self.collection_name)
            self.embedding_model = saved_cfg.get("embedding_model", self.embedding_model)
            logger.info("Loaded vector store config from %s", config_file)

        logger.info("Loading embedding model: %s", self.embedding_model)
        self.embedder = SentenceTransformer(self.embedding_model)

        logger.info("Opening ChromaDB at %s (collection=%s)", store_path, self.collection_name)
        self.client = chromadb.PersistentClient(path=str(store_path))
        self.collection = self.client.get_collection(name=self.collection_name)
        logger.info("Vector store ready (%d chunks indexed)", self.collection.count())

    @property
    def is_ready(self) -> bool:
        return self.embedder is not None and self.collection is not None

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        topic: str | None = None,
    ) -> list[dict]:
        if not self.is_ready:
            raise RuntimeError("RetrievalService is not loaded.")

        k = top_k or self.top_k
        query_embedding = self.embedder.encode([query], normalize_embeddings=True).tolist()
        where_filter = {"topic": topic} if topic else None

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        hits = []
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "topic": meta.get("topic", "general"),
                "chapter": meta.get("chapter", ""),
                "section": meta.get("section", ""),
                "page": meta.get("page", "?"),
                "score": round(1 - dist, 4),
            })
        return hits
