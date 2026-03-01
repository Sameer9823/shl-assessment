"""
Generate predictions on the unlabeled test set.
Outputs a CSV in the required submission format:
    query, Assessment_url

Usage:
    python evaluation/generate_predictions.py
    python evaluation/generate_predictions.py --test data/test.csv --output data/predictions.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.recommender import recommend

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def generate_predictions(
    test_path: str = "data/test.csv",
    output_path: str = "data/predictions.csv",
    n_results: int = 10,
) -> pd.DataFrame:
    """
    Run recommender on all test queries and save predictions CSV.

    Args:
        test_path: Path to unlabeled test CSV (single 'query' column).
        output_path: Output path for predictions CSV.
        n_results: Number of recommendations per query (max 10).

    Returns:
        DataFrame with columns [query, Assessment_url].
    """
    test_path = Path(test_path)
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found at: {test_path}")

    # Load test queries
    df_test = pd.read_csv(test_path)
    df_test.columns = [c.strip().lower() for c in df_test.columns]
    query_col = next((c for c in df_test.columns if "query" in c), df_test.columns[0])
    queries = df_test[query_col].dropna().unique().tolist()

    logger.info(f"Loaded {len(queries)} test queries from {test_path}")

    # Generate predictions
    rows = []
    for i, query in enumerate(queries):
        logger.info(f"[{i+1}/{len(queries)}] Predicting for: '{str(query)[:60]}...'")
        try:
            results = recommend(str(query), n_results=n_results)
            for result in results:
                rows.append({
                    "query": query,
                    "Assessment_url": result["url"],
                })
            logger.info(f"  → {len(results)} recommendations generated")
        except Exception as e:
            logger.error(f"  → Failed: {e}")
            rows.append({"query": query, "Assessment_url": ""})

    # Build DataFrame
    df_predictions = pd.DataFrame(rows, columns=["query", "Assessment_url"])

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_predictions.to_csv(output_path, index=False)

    logger.info(f"Predictions saved to {output_path}")
    logger.info(f"Total rows: {len(df_predictions)}")

    # Summary
    per_query = df_predictions.groupby("query").size()
    logger.info(f"Predictions per query:\n{per_query.to_string()}")

    return df_predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate predictions on test set")
    parser.add_argument("--test", default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--output", default="data/predictions.csv", help="Output CSV path")
    parser.add_argument("--n", type=int, default=10, help="Number of recommendations per query")
    args = parser.parse_args()

    generate_predictions(test_path=args.test, output_path=args.output, n_results=args.n)
