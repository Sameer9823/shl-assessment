"""
Embedder
---------
Loads the sentence-transformer model, encodes assessment texts,
and indexes them into ChromaDB.

Also provides the encode() method used at query time.
"""

import json
import logging
from pathlib import Path
from typing import Union

import numpy as np
import yaml
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

EMB_CFG = CONFIG["embedding"]
RET_CFG = CONFIG["retrieval"]

DATA_PATH = Path(__file__).parent.parent / "data" / "assessments.json"


def build_embed_text(assessment: dict) -> str:
    """
    Construct the text string to embed for a given assessment.
    Combines name + test types + description for rich semantic representation.
    """
    name = assessment.get("name", "")
    test_types = ", ".join(assessment.get("test_type", []))
    description = assessment.get("description", "")
    duration = assessment.get("duration", 0)

    parts = []
    if name:
        parts.append(f"Assessment: {name}.")
    if test_types:
        parts.append(f"Test Types: {test_types}.")
    if description:
        parts.append(description)
    if duration:
        parts.append(f"Duration: {duration} minutes.")

    return " ".join(parts)


class Embedder:
    """
    Manages the embedding model and ChromaDB collection.
    Singleton-style: initialized once, reused across requests.
    """

    def __init__(self):
        self.model_name = EMB_CFG["model_name"]
        self.device = EMB_CFG.get("device", "cpu")
        self.batch_size = EMB_CFG.get("batch_size", 32)
        self.collection_name = RET_CFG["collection_name"]
        self.chroma_path = RET_CFG["chroma_persist_path"]

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)

        self.chroma_client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{self.collection_name}' loaded. "
            f"Items: {self.collection.count()}"
        )

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string to a dense vector."""
        vec = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts in batches."""
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vecs

    def index_assessments(self, assessments: list[dict]):
        """
        Build or rebuild the ChromaDB index from a list of assessment dicts.
        Clears existing data and re-indexes.
        """
        if not assessments:
            raise ValueError("Cannot index empty assessments list.")

        logger.info(f"Indexing {len(assessments)} assessments...")

        # Build texts
        texts = [build_embed_text(a) for a in assessments]

        # Encode in batches
        embeddings = self.encode_batch(texts)

        # Prepare ChromaDB payloads
        ids = []
        metas = []
        for a in assessments:
            # ChromaDB metadata values must be str/int/float/bool
            meta = {
                "name": str(a.get("name", "")),
                "url": str(a.get("url", "")),
                "description": str(a.get("description", ""))[:1000],  # truncate
                "duration": int(a.get("duration", 0)),
                "adaptive_support": str(a.get("adaptive_support", "No")),
                "remote_support": str(a.get("remote_support", "No")),
                # Store test_type as pipe-separated string (ChromaDB limitation)
                "test_type": "|".join(a.get("test_type", [])),
                "test_type_codes": "|".join(a.get("test_type_codes", [])),
            }
            ids.append(a["url"])
            metas.append(meta)

        # Clear existing collection and re-add
        existing = self.collection.count()
        if existing > 0:
            logger.info(f"Clearing {existing} existing items from collection...")
            all_ids = self.collection.get()["ids"]
            if all_ids:
                self.collection.delete(ids=all_ids)

        # Add in batches to avoid memory issues
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_metas = metas[i : i + batch_size]
            batch_docs = texts[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size].tolist()

            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embs,
                documents=batch_docs,
                metadatas=batch_metas,
            )

        logger.info(f"Indexing complete. Collection now has {self.collection.count()} items.")

    def load_and_index(self, data_path: Path = DATA_PATH):
        """Load assessments from JSON and index into ChromaDB."""
        with open(data_path, encoding="utf-8") as f:
            assessments = json.load(f)
        logger.info(f"Loaded {len(assessments)} assessments from {data_path}")
        self.index_assessments(assessments)
        return assessments

    def is_indexed(self) -> bool:
        """Check if the collection already has data."""
        return self.collection.count() > 0


# Module-level singleton (lazy initialized)
_embedder_instance: Embedder | None = None


def get_embedder() -> Embedder:
    """Get or create the global Embedder singleton."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = Embedder()
    return _embedder_instance
