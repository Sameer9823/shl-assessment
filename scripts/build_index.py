"""
CLI script to build (or rebuild) the ChromaDB vector index
from the scraped assessments JSON file.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --data data/assessments.json
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.embedder import get_embedder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main(data_path: str):
    path = Path(data_path)
    if not path.exists():
        logger.error(f"Data file not found: {path}")
        logger.error("Run 'python scripts/run_scraper.py' first to generate assessment data.")
        sys.exit(1)

    logger.info(f"Loading assessments from {path}")
    embedder = get_embedder()
    assessments = embedder.load_and_index(data_path=path)

    count = embedder.collection.count()
    logger.info(f"Index built successfully. {count} assessments indexed in ChromaDB.")

    if count < 377:
        logger.warning(
            f"Only {count} assessments indexed. Expected >= 377. "
            "Re-run the scraper to ensure full catalog coverage."
        )
    else:
        logger.info("Validation passed: >= 377 assessments indexed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ChromaDB vector index")
    parser.add_argument(
        "--data",
        default="data/assessments.json",
        help="Path to scraped assessments JSON (default: data/assessments.json)",
    )
    args = parser.parse_args()
    main(args.data)
