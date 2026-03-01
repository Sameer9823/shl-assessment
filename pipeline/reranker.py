"""
Reranker
---------
Two-stage reranking:
1. Domain Balancing: ensures multi-domain queries get balanced results
2. MMR (Maximal Marginal Relevance): reduces near-duplicate assessments

Both stages operate on candidate dicts produced by the Retriever.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

RERANK_CFG = CONFIG["reranking"]
MMR_LAMBDA = RERANK_CFG["mmr_lambda"]
FINAL_N = RERANK_CFG["final_n"]
MIN_N = RERANK_CFG["min_n"]


def domain_balance(
    candidates: list[dict],
    required_domains: list[str],
    n_results: int = FINAL_N,
) -> list[dict]:
    """
    Rerank candidates to ensure domain coverage across required_domains.

    Strategy:
    - Allocate floor(n_results / len(domains)) slots per domain
    - Fill via round-robin from each domain bucket
    - Fill remaining slots from leftover candidates by score

    Args:
        candidates: List of assessment dicts with 'test_type_codes' and 'score'.
        required_domains: List of test type code strings (e.g. ['K', 'P']).
        n_results: Target number of results.

    Returns:
        Reranked list of at most n_results assessments.
    """
    if not required_domains or len(required_domains) <= 1:
        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:n_results]

    # Bucket candidates by domain
    domain_buckets: dict[str, list[dict]] = {d: [] for d in required_domains}
    overflow: list[dict] = []

    # Sort candidates by score first so each bucket gets best items
    sorted_candidates = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

    for candidate in sorted_candidates:
        cand_codes = set(candidate.get("test_type_codes", []))
        placed = False
        for domain in required_domains:
            if domain in cand_codes:
                domain_buckets[domain].append(candidate)
                placed = True
                break  # place in first matching domain bucket only
        if not placed:
            overflow.append(candidate)

    # Round-robin interleaving
    balanced = []
    bucket_iters = {d: iter(v) for d, v in domain_buckets.items()}

    while len(balanced) < n_results:
        added_any = False
        for domain in required_domains:
            if len(balanced) >= n_results:
                break
            try:
                item = next(bucket_iters[domain])
                # Avoid duplicates (same URL)
                if item["url"] not in {b["url"] for b in balanced}:
                    balanced.append(item)
                    added_any = True
            except StopIteration:
                pass
        if not added_any:
            break  # all buckets exhausted

    # Fill remaining from overflow
    remaining_slots = n_results - len(balanced)
    existing_urls = {b["url"] for b in balanced}
    for item in overflow:
        if remaining_slots <= 0:
            break
        if item["url"] not in existing_urls:
            balanced.append(item)
            existing_urls.add(item["url"])
            remaining_slots -= 1

    logger.debug(
        f"Domain balance: {len(balanced)} results across {len(required_domains)} domains. "
        f"Distribution: { {d: sum(1 for b in balanced if d in b.get('test_type_codes', [])) for d in required_domains} }"
    )
    return balanced


def mmr_rerank(
    candidates: list[dict],
    query_vec: np.ndarray,
    lambda_: float = MMR_LAMBDA,
    k: int = FINAL_N,
) -> list[dict]:
    """
    Maximal Marginal Relevance reranking.

    Selects items that are both relevant to the query AND diverse from each other.

    MMR score = lambda * relevance(item, query) - (1 - lambda) * max_similarity(item, selected)

    Args:
        candidates: List of assessment dicts. Must contain '_embedding' key.
        query_vec: Normalized query embedding (np.ndarray).
        lambda_: Trade-off between relevance (1.0) and diversity (0.0). Default 0.7.
        k: Number of items to select.

    Returns:
        Top-k diverse and relevant assessments.
    """
    if len(candidates) <= k:
        return candidates

    # Extract embeddings
    vecs = []
    valid_candidates = []
    for c in candidates:
        emb = c.get("_embedding")
        if emb is not None:
            vecs.append(np.array(emb, dtype=np.float32))
            valid_candidates.append(c)
        else:
            # Use score as proxy if embedding not available
            vecs.append(None)
            valid_candidates.append(c)

    candidates = valid_candidates

    selected_indices = []
    selected_vecs = []

    remaining_indices = list(range(len(candidates)))

    while len(selected_indices) < k and remaining_indices:
        scores = []

        for idx in remaining_indices:
            vec = vecs[idx]

            if vec is not None:
                # Relevance: cosine similarity with query
                relevance = float(np.dot(query_vec, vec))
            else:
                # Fall back to stored score
                relevance = candidates[idx].get("score", 0.0)

            # Diversity penalty: max similarity to already selected items
            if selected_vecs and vec is not None:
                sims_to_selected = [float(np.dot(vec, sv)) for sv in selected_vecs if sv is not None]
                max_sim = max(sims_to_selected) if sims_to_selected else 0.0
            else:
                max_sim = 0.0

            mmr_score = lambda_ * relevance - (1 - lambda_) * max_sim
            scores.append((idx, mmr_score))

        # Pick item with highest MMR score
        best_idx, best_score = max(scores, key=lambda x: x[1])
        selected_indices.append(best_idx)
        if vecs[best_idx] is not None:
            selected_vecs.append(vecs[best_idx])
        remaining_indices.remove(best_idx)

    return [candidates[i] for i in selected_indices]


def rerank(
    candidates: list[dict],
    query_vec: np.ndarray,
    required_domains: list[str],
    n_results: int = FINAL_N,
    lambda_: float = MMR_LAMBDA,
) -> list[dict]:
    """
    Full reranking pipeline:
        1. Domain balancing (pool = 30 candidates → 20 balanced)
        2. MMR (20 → final n_results)

    Args:
        candidates: Raw retrieval results with 'score' and '_embedding'.
        query_vec: Query embedding for MMR.
        required_domains: Domain codes for balancing.
        n_results: Final number of results to return.
        lambda_: MMR diversity trade-off.

    Returns:
        Final ranked list of n_results assessments.
    """
    # Stage 1: Domain balancing (over-retrieve then balance)
    intermediate_n = min(len(candidates), max(n_results * 2, 20))
    balanced = domain_balance(candidates, required_domains, n_results=intermediate_n)

    # Stage 2: MMR for diversity
    final = mmr_rerank(balanced, query_vec, lambda_=lambda_, k=n_results)

    # Enforce min/max bounds
    if len(final) < MIN_N and len(candidates) >= MIN_N:
        # Safety fallback: just return top by score
        all_sorted = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)
        seen = {f["url"] for f in final}
        for c in all_sorted:
            if c["url"] not in seen:
                final.append(c)
                seen.add(c["url"])
            if len(final) >= n_results:
                break

    return final[:n_results]
