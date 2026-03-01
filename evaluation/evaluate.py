"""
Evaluate the recommendation system on the labeled training set.

Usage:
    python evaluation/evaluate.py
    python evaluation/evaluate.py --data data/train.csv --k 10 --verbose
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.metrics import evaluate_all
from pipeline.recommender import recommend

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_ground_truth(csv_path: Path) -> dict[str, list[str]]:
    """
    Load labeled train CSV into ground truth dict.

    Expected CSV format:
        query, url
        "query text", "https://www.shl.com/..."
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Handle different possible column names
    query_col = next((c for c in df.columns if "query" in c), df.columns[0])
    url_col = next((c for c in df.columns if "url" in c or "assessment" in c), df.columns[1])

    ground_truth = {}
    for query, group in df.groupby(query_col):
        ground_truth[query] = group[url_col].dropna().tolist()

    logger.info(f"Loaded ground truth: {len(ground_truth)} queries")
    return ground_truth


def run_evaluation(
    data_path: str = "data/train.csv",
    k: int = 10,
    verbose: bool = True,
    save_results: bool = True,
) -> dict:
    """
    Run full evaluation pipeline.

    Args:
        data_path: Path to labeled train CSV.
        k: Recall@K cutoff.
        verbose: Print per-query results.
        save_results: Save results to JSON file.

    Returns:
        Evaluation results dict.
    """
    csv_path = Path(data_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Train data not found at: {csv_path}")

    ground_truth = load_ground_truth(csv_path)

    # Generate predictions
    logger.info("Generating predictions on train set...")
    predictions = {}
    for i, (query, relevant) in enumerate(ground_truth.items()):
        logger.info(f"[{i+1}/{len(ground_truth)}] Processing: '{query[:60]}...'")
        try:
            results = recommend(query, n_results=k)
            predictions[query] = [r["url"] for r in results]
        except Exception as e:
            logger.error(f"Failed to get predictions for query: {e}")
            predictions[query] = []

    # Evaluate
    results = evaluate_all(predictions, ground_truth, k=k, verbose=verbose)

    # Save
    if save_results:
        output_path = Path("data") / "evaluation_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Remove per_query missed lists for cleaner JSON (optional)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to {output_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SHL Recommender on train set")
    parser.add_argument("--data", default="data/train.csv", help="Path to labeled train CSV")
    parser.add_argument("--k", type=int, default=10, help="Recall@K cutoff")
    parser.add_argument("--verbose", action="store_true", default=True, help="Print per-query results")
    args = parser.parse_args()

    run_evaluation(data_path=args.data, k=args.k, verbose=args.verbose)
