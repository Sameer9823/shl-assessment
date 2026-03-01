"""
Evaluation Metrics
-------------------
Implements Recall@K and Mean Recall@K as specified in the assignment.

Also includes:
- Precision@K
- Per-query breakdown for error analysis
"""

import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def recall_at_k(
    predicted_urls: List[str],
    relevant_urls: List[str],
    k: int = 10,
) -> float:
    """
    Compute Recall@K for a single query.

    Recall@K = |relevant ∩ top-K predicted| / |relevant|

    Args:
        predicted_urls: Ordered list of predicted assessment URLs.
        relevant_urls: Ground-truth list of relevant assessment URLs.
        k: Cut-off rank.

    Returns:
        Float in [0, 1]. Returns 0.0 if no relevant items.
    """
    if not relevant_urls:
        logger.warning("Empty relevant_urls — cannot compute recall")
        return 0.0

    # Normalize URLs (strip trailing slashes, lowercase)
    predicted_top_k = {normalize_url(u) for u in predicted_urls[:k]}
    relevant_set = {normalize_url(u) for u in relevant_urls}

    hits = len(predicted_top_k & relevant_set)
    return hits / len(relevant_set)


def precision_at_k(
    predicted_urls: List[str],
    relevant_urls: List[str],
    k: int = 10,
) -> float:
    """
    Compute Precision@K for a single query.

    Precision@K = |relevant ∩ top-K predicted| / K
    """
    if not predicted_urls:
        return 0.0

    predicted_top_k = {normalize_url(u) for u in predicted_urls[:k]}
    relevant_set = {normalize_url(u) for u in relevant_urls}

    hits = len(predicted_top_k & relevant_set)
    return hits / k


def mean_recall_at_k(
    predictions: Dict[str, List[str]],
    ground_truth: Dict[str, List[str]],
    k: int = 10,
) -> float:
    """
    Compute Mean Recall@K across all queries.

    MeanRecall@K = (1/N) * Σ Recall@K_i

    Args:
        predictions: Dict mapping query -> list of predicted URLs (ordered).
        ground_truth: Dict mapping query -> list of relevant URLs.
        k: Cut-off rank.

    Returns:
        Float in [0, 1].
    """
    scores = []
    for query, relevant in ground_truth.items():
        predicted = predictions.get(query, [])
        score = recall_at_k(predicted, relevant, k)
        scores.append(score)

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def evaluate_all(
    predictions: Dict[str, List[str]],
    ground_truth: Dict[str, List[str]],
    k: int = 10,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Full evaluation report for all queries.

    Returns dict with keys:
        mean_recall_at_k, mean_precision_at_k, per_query (dict)
    """
    per_query = {}
    recall_scores = []
    precision_scores = []

    for query, relevant in ground_truth.items():
        predicted = predictions.get(query, [])
        r = recall_at_k(predicted, relevant, k)
        p = precision_at_k(predicted, relevant, k)
        per_query[query] = {
            "recall_at_k": r,
            "precision_at_k": p,
            "predicted_count": len(predicted[:k]),
            "relevant_count": len(relevant),
            "hits": len(
                {normalize_url(u) for u in predicted[:k]}
                & {normalize_url(u) for u in relevant}
            ),
            "missed": [
                u for u in relevant
                if normalize_url(u) not in {normalize_url(p) for p in predicted[:k]}
            ],
        }
        recall_scores.append(r)
        precision_scores.append(p)

        if verbose:
            logger.info(
                f"Query: '{query[:60]}...' | "
                f"Recall@{k}: {r:.3f} | "
                f"Precision@{k}: {p:.3f} | "
                f"Hits: {per_query[query]['hits']}/{per_query[query]['relevant_count']}"
            )

    result = {
        "mean_recall_at_k": sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        "mean_precision_at_k": sum(precision_scores) / len(precision_scores) if precision_scores else 0.0,
        "num_queries": len(ground_truth),
        "k": k,
        "per_query": per_query,
    }

    if verbose:
        print("\n" + "=" * 60)
        print(f"EVALUATION SUMMARY (K={k})")
        print("=" * 60)
        print(f"Mean Recall@{k}:    {result['mean_recall_at_k']:.4f}")
        print(f"Mean Precision@{k}: {result['mean_precision_at_k']:.4f}")
        print(f"Queries evaluated: {result['num_queries']}")
        print("=" * 60)

    return result


def normalize_url(url: str) -> str:
    """Normalize URL for comparison: lowercase, strip trailing slash."""
    if not url:
        return ""
    return url.lower().rstrip("/")
