"""
Unit tests for pipeline components (query expander, reranker).
Tests that don't require a live ChromaDB or LLM connection.

Run with: pytest tests/test_pipeline.py -v
"""

import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.reranker import domain_balance, mmr_rerank
from pipeline.query_expander import QueryExpander


# ──────────────────────────────────────────────
# Reranker tests
# ──────────────────────────────────────────────

def make_candidate(url: str, score: float, codes: list[str]) -> dict:
    """Helper to build mock candidate dicts."""
    type_map = {
        "K": "Knowledge & Skills",
        "P": "Personality & Behavior",
        "A": "Ability & Aptitude",
        "C": "Competencies",
    }
    return {
        "url": url,
        "name": f"Assessment {url}",
        "description": f"Description for {url}",
        "score": score,
        "test_type_codes": codes,
        "test_type": [type_map.get(c, c) for c in codes],
        "duration": 30,
        "adaptive_support": "No",
        "remote_support": "Yes",
        "_embedding": np.random.rand(768).astype(np.float32).tolist(),
    }


class TestDomainBalance:
    def test_single_domain_no_balancing(self):
        """Single domain should return top-N by score."""
        candidates = [
            make_candidate(f"url{i}", score=1 - i * 0.1, codes=["K"])
            for i in range(10)
        ]
        result = domain_balance(candidates, required_domains=["K"], n_results=5)
        assert len(result) == 5

    def test_two_domain_interleaving(self):
        """Results should contain items from both K and P domains."""
        k_items = [make_candidate(f"k{i}", score=0.9 - i * 0.05, codes=["K"]) for i in range(5)]
        p_items = [make_candidate(f"p{i}", score=0.8 - i * 0.05, codes=["P"]) for i in range(5)]
        candidates = k_items + p_items

        result = domain_balance(candidates, required_domains=["K", "P"], n_results=6)

        result_codes = [set(r["test_type_codes"]) for r in result]
        k_in_result = sum(1 for c in result_codes if "K" in c)
        p_in_result = sum(1 for c in result_codes if "P" in c)

        assert k_in_result >= 2, "Should have at least 2 K-type assessments"
        assert p_in_result >= 2, "Should have at least 2 P-type assessments"

    def test_no_duplicates(self):
        """Result should not contain duplicate URLs."""
        candidates = [make_candidate("url1", 0.9, ["K"])] * 5 + \
                     [make_candidate(f"url{i}", 0.8 - i * 0.1, ["P"]) for i in range(2, 7)]
        result = domain_balance(candidates, required_domains=["K", "P"], n_results=8)
        urls = [r["url"] for r in result]
        assert len(urls) == len(set(urls)), "Duplicate URLs found in results"

    def test_respects_n_results(self):
        """Should never return more than n_results."""
        candidates = [make_candidate(f"url{i}", 0.9 - i * 0.01, ["K"]) for i in range(20)]
        result = domain_balance(candidates, required_domains=["K"], n_results=10)
        assert len(result) <= 10


class TestMMRRerank:
    def test_output_length(self):
        """Should return exactly k items when enough candidates."""
        np.random.seed(42)
        candidates = [make_candidate(f"url{i}", 0.9, ["K"]) for i in range(20)]
        query_vec = np.random.rand(768).astype(np.float32)
        result = mmr_rerank(candidates, query_vec, k=5)
        assert len(result) == 5

    def test_no_duplicates(self):
        """MMR should never select the same item twice."""
        np.random.seed(42)
        candidates = [make_candidate(f"url{i}", 0.9, ["K"]) for i in range(15)]
        query_vec = np.random.rand(768).astype(np.float32)
        result = mmr_rerank(candidates, query_vec, k=10)
        urls = [r["url"] for r in result]
        assert len(urls) == len(set(urls))

    def test_fewer_candidates_than_k(self):
        """Should return all candidates if fewer than k."""
        np.random.seed(42)
        candidates = [make_candidate(f"url{i}", 0.9, ["K"]) for i in range(3)]
        query_vec = np.random.rand(768).astype(np.float32)
        result = mmr_rerank(candidates, query_vec, k=10)
        assert len(result) == 3


# ──────────────────────────────────────────────
# Query Expander tests (fallback only — no LLM needed)
# ──────────────────────────────────────────────

class TestQueryExpanderFallback:
    def setup_method(self):
        self.expander = QueryExpander()

    def test_technical_query_gets_k_domain(self):
        result = self.expander._fallback_expansion(
            "Looking for a Python developer with SQL skills"
        )
        assert "K" in result["domains"]

    def test_behavioral_query_gets_p_domain(self):
        result = self.expander._fallback_expansion(
            "Need someone who can collaborate with stakeholders and lead teams"
        )
        assert "P" in result["domains"]

    def test_mixed_query_gets_multiple_domains(self):
        result = self.expander._fallback_expansion(
            "Java developer who communicates well and solves problems analytically"
        )
        domains = result["domains"]
        assert len(domains) >= 2

    def test_fallback_has_required_keys(self):
        result = self.expander._fallback_expansion("Any query")
        required_keys = {"expanded_query", "domains", "skills", "seniority", "role_type", "reasoning"}
        assert required_keys.issubset(result.keys())

    def test_seniority_detection_senior(self):
        seniority = self.expander._infer_seniority("Senior data scientist with 8 years experience")
        assert seniority == "senior"

    def test_seniority_detection_junior(self):
        seniority = self.expander._infer_seniority("Entry level graduate software engineer")
        assert seniority == "junior"
