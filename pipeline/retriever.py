"""
Retriever
----------
Performs vector similarity search against the ChromaDB collection.
Returns top-K candidate assessments with similarity scores.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from pipeline.embedder import get_embedder

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

RET_CFG = CONFIG["retrieval"]
TOP_K = RET_CFG["top_k_candidates"]


def _deserialize_metadata(meta: dict) -> dict:
    """
    Convert ChromaDB metadata back to proper Python types.
    Specifically, split pipe-separated test_type strings back to lists.
    """
    result = dict(meta)
    if "test_type" in result:
        raw = result["test_type"]
        result["test_type"] = [t for t in raw.split("|") if t] if raw else []
    if "test_type_codes" in result:
        raw = result["test_type_codes"]
        result["test_type_codes"] = [t for t in raw.split("|") if t] if raw else []
    if "duration" in result:
        result["duration"] = int(result["duration"])
    return result


class Retriever:
    """
    Wraps ChromaDB vector search with optional metadata filtering.
    """

    def __init__(self):
        self.embedder = get_embedder()
        self.collection = self.embedder.collection

    def retrieve(
        self,
        query_text: str,
        top_k: int = TOP_K,
        filter_test_types: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Embed query_text and search the collection for top_k nearest neighbors.

        Args:
            query_text: The (possibly LLM-expanded) query string.
            top_k: Number of candidates to retrieve before reranking.
            filter_test_types: Optional list of test type codes to filter by.
                               If provided, only assessments with those codes are returned.

        Returns:
            List of assessment dicts, each with an added 'score' field (0-1, higher = better).
        """
        query_vec = self.embedder.encode(query_text)

        # Build ChromaDB where filter if needed
        where_filter = None
        if filter_test_types and len(filter_test_types) == 1:
            # ChromaDB supports $contains for string fields
            where_filter = {
                "test_type_codes": {"$contains": filter_test_types[0]}
            }

        try:
            results = self.collection.query(
                query_embeddings=[query_vec.tolist()],
                n_results=min(top_k, self.collection.count()),
                include=["metadatas", "distances", "embeddings"],
                where=where_filter,
            )
        except Exception as e:
            logger.warning(f"ChromaDB query failed with filter, retrying without: {e}")
            results = self.collection.query(
                query_embeddings=[query_vec.tolist()],
                n_results=min(top_k, self.collection.count()),
                include=["metadatas", "distances", "embeddings"],
            )

        candidates = []
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        embeddings = results.get("embeddings", [[]])[0]

        for meta, dist, emb in zip(metadatas, distances, embeddings):
            assessment = _deserialize_metadata(meta)
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score [0, 1]
            assessment["score"] = float(1 - dist / 2)
            assessment["_embedding"] = emb  # stored for MMR reranking
            candidates.append(assessment)

        logger.debug(f"Retrieved {len(candidates)} candidates for query")
        return candidates

    def retrieve_by_domain(
        self, query_text: str, domains: list[str], top_k_per_domain: int = 10
    ) -> dict[str, list[dict]]:
        """
        Retrieve candidates separately for each domain.
        Useful for guaranteed domain coverage.

        Returns:
            Dict mapping domain code -> list of top candidates for that domain.
        """
        domain_results = {}
        query_vec = self.embedder.encode(query_text)

        for domain in domains:
            try:
                results = self.collection.query(
                    query_embeddings=[query_vec.tolist()],
                    n_results=min(top_k_per_domain, self.collection.count()),
                    include=["metadatas", "distances", "embeddings"],
                    where={"test_type_codes": {"$contains": domain}},
                )
                candidates = []
                for meta, dist, emb in zip(
                    results["metadatas"][0],
                    results["distances"][0],
                    results["embeddings"][0],
                ):
                    a = _deserialize_metadata(meta)
                    a["score"] = float(1 - dist / 2)
                    a["_embedding"] = emb
                    candidates.append(a)
                domain_results[domain] = candidates
            except Exception as e:
                logger.warning(f"Domain-specific query failed for {domain}: {e}")
                domain_results[domain] = []

        return domain_results


# Module-level singleton
_retriever_instance: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
    return _retriever_instance
