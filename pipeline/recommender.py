"""
Recommender
------------
Orchestrates the full online recommendation pipeline:
    1. Optional URL fetching (if input is a URL)
    2. LLM query expansion
    3. Vector retrieval
    4. Domain balancing + MMR reranking
    5. Result formatting

This is the single entry point for the API layer.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from api.url_fetcher import fetch_jd_from_url
from pipeline.embedder import get_embedder
from pipeline.query_expander import get_expander
from pipeline.retriever import get_retriever
from pipeline.reranker import rerank

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

RERANK_CFG = CONFIG["reranking"]
FINAL_N = RERANK_CFG["final_n"]
MIN_N = RERANK_CFG["min_n"]
MMR_LAMBDA = RERANK_CFG["mmr_lambda"]
TOP_K = CONFIG["retrieval"]["top_k_candidates"]


def _clean_result(assessment: dict) -> dict:
    """Remove internal fields before returning to API consumer."""
    return {
        "name": assessment.get("name", ""),
        "url": assessment.get("url", ""),
        "description": assessment.get("description", ""),
        "test_type": assessment.get("test_type", []),
        "duration": int(assessment.get("duration", 0)),
        "adaptive_support": assessment.get("adaptive_support", "No"),
        "remote_support": assessment.get("remote_support", "No"),
    }


class Recommender:
    """
    End-to-end recommendation pipeline.
    All components are lazy-loaded singletons.
    """

    def __init__(self):
        self._embedder = None
        self._retriever = None
        self._expander = None

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = get_retriever()
        return self._retriever

    @property
    def expander(self):
        if self._expander is None:
            self._expander = get_expander()
        return self._expander

    def recommend(
        self,
        query: str,
        n_results: int = FINAL_N,
        min_results: int = MIN_N,
    ) -> list[dict]:
        """
        Main recommendation method.

        Args:
            query: Raw user input — natural language, JD text, or URL.
            n_results: Max number of recommendations to return (max 10).
            min_results: Minimum number to return (min 5).

        Returns:
            List of assessment dicts (cleaned, no internal fields).
        """
        n_results = min(10, max(1, n_results))  # enforce API bounds

        # Step 1: Resolve URL input
        resolved_query = query.strip()
        if resolved_query.lower().startswith("http"):
            logger.info(f"Detected URL input, fetching JD text from: {resolved_query}")
            resolved_query = fetch_jd_from_url(resolved_query)
            if not resolved_query:
                logger.warning("URL fetch returned empty text, using original URL as query")
                resolved_query = query

        logger.info(f"Processing query ({len(resolved_query)} chars)")

        # Step 2: LLM query expansion
        expansion = self.expander.expand(resolved_query)
        expanded_text = expansion.get("expanded_query", resolved_query)
        domains = expansion.get("domains", [])
        logger.info(f"Expanded query domains: {domains}")
        logger.debug(f"Expansion result: {expansion}")

        # Step 3: Vector retrieval
        candidates = self.retriever.retrieve(
            query_text=expanded_text,
            top_k=TOP_K,
        )

        if not candidates:
            logger.warning("No candidates retrieved — check ChromaDB index")
            return []

        # Step 4: Encode query for MMR
        query_vec = self.embedder.encode(expanded_text)

        # Step 5: Domain balancing + MMR reranking
        final = rerank(
            candidates=candidates,
            query_vec=query_vec,
            required_domains=domains,
            n_results=n_results,
            lambda_=MMR_LAMBDA,
        )

        # Step 6: Safety net — ensure minimum results
        if len(final) < min_results:
            logger.warning(
                f"Only {len(final)} results after reranking. "
                f"Padding to {min_results} from raw candidates."
            )
            seen_urls = {f["url"] for f in final}
            for c in sorted(candidates, key=lambda x: x.get("score", 0), reverse=True):
                if c["url"] not in seen_urls:
                    final.append(c)
                    seen_urls.add(c["url"])
                if len(final) >= min_results:
                    break

        # Clean and return
        results = [_clean_result(a) for a in final[:n_results]]
        logger.info(f"Returning {len(results)} recommendations")
        return results


# Module-level singleton
_recommender_instance: Recommender | None = None


def get_recommender() -> Recommender:
    global _recommender_instance
    if _recommender_instance is None:
        _recommender_instance = Recommender()
    return _recommender_instance


def recommend(query: str, n_results: int = 10) -> list[dict]:
    """Convenience function for use in scripts and evaluation."""
    return get_recommender().recommend(query, n_results=n_results)
