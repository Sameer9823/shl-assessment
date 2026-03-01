"""
CLI script to run the SHL catalog scraper.

Usage:
    python scripts/run_scraper.py
    python scripts/run_scraper.py --output data/assessments.json
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scraper.catalog_scraper import SHLCatalogScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main(output_path: str):
    scraper = SHLCatalogScraper()
    assessments = await scraper.scrape_all()

    valid = scraper.validate()
    scraper.save(Path(output_path))

    if not valid:
        logger.warning(
            "Scraping completed but fewer than 377 assessments found. "
            "Review selectors in catalog_scraper.py and detail_parser.py."
        )
        sys.exit(1)

    logger.info(f"SUCCESS: {len(assessments)} assessments saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape SHL product catalog")
    parser.add_argument(
        "--output",
        default="data/assessments.json",
        help="Output path for scraped data (default: data/assessments.json)",
    )
    args = parser.parse_args()

    asyncio.run(main(args.output))
