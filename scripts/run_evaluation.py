"""
CLI script to run evaluation on the labeled train set.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --data data/train.csv --k 10
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.evaluate import run_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate recommender on train set")
    parser.add_argument("--data", default="data/train.csv", help="Labeled train CSV path")
    parser.add_argument("--k", type=int, default=10, help="Recall@K value")
    args = parser.parse_args()

    results = run_evaluation(data_path=args.data, k=args.k, verbose=True)
    print(f"\nFinal Mean Recall@{args.k}: {results['mean_recall_at_k']:.4f}")
