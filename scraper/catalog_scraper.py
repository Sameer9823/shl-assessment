"""
SHL Product Catalog Scraper
----------------------------
Scrapes all "Individual Test Solutions" from:
    https://www.shl.com/solutions/products/product-catalog/

Strategy:
  - Uses ?type=1 query param to filter Individual Test Solutions only
  - Uses ?start=N for pagination (SHL uses start=0,12,24,... offsets)
  - Parses the table rows directly from the catalog pages
  - Visits each detail page for full metadata

Usage:
    python scripts/run_scraper.py
"""

import asyncio
import json
import logging
from pathlib import Path

import yaml
from playwright.async_api import async_playwright, Page

from scraper.detail_parser import parse_detail_page
from scraper.utils import normalize_url, clean_text

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

SCRAPER_CFG = CONFIG["scraper"]
DELAY = SCRAPER_CFG["delay_between_requests"]
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "assessments.json"

# SHL catalog URLs
# type=1 = Individual Test Solutions, type=2 = Pre-packaged Job Solutions
CATALOG_BASE = "https://www.shl.com/solutions/products/product-catalog/"

# SHL paginates with ?start=0&type=1, ?start=12&type=1, etc.
# Each page shows 12 items. We'll try up to 40 pages (480 items max)
PAGE_SIZE = 12
MAX_PAGES = 40


class SHLCatalogScraper:
    def __init__(self):
        self.assessments: list[dict] = []
        self.visited_urls: set[str] = set()

    async def scrape_all(self) -> list[dict]:
        """Main entry point."""
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1280, "height": 800},
            )

            # Step 1: Collect all assessment URLs via paginated catalog
            all_urls = await self._collect_all_urls(context)
            logger.info(f"Total unique assessment URLs found: {len(all_urls)}")

            # Step 2: Scrape each detail page
            for i, url in enumerate(all_urls):
                if url in self.visited_urls:
                    continue
                self.visited_urls.add(url)

                logger.info(f"[{i+1}/{len(all_urls)}] Scraping: {url}")
                try:
                    detail_page = await context.new_page()
                    await detail_page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    await asyncio.sleep(1)

                    assessment = await parse_detail_page(detail_page, url)
                    await detail_page.close()

                    if assessment.get("name"):
                        self.assessments.append(assessment)
                        logger.info(f"  ✓ {assessment['name']} | types={assessment['test_type']}")
                    else:
                        logger.warning(f"  ✗ No name extracted from {url}")

                except Exception as e:
                    logger.error(f"  ✗ Error scraping {url}: {e}")
                    try:
                        await detail_page.close()
                    except Exception:
                        pass

                await asyncio.sleep(DELAY)

            await browser.close()

        logger.info(f"Scraping complete. Total assessments: {len(self.assessments)}")
        return self.assessments

    async def _collect_all_urls(self, context) -> list[str]:
        """
        Collect all Individual Test Solution URLs by iterating through
        paginated catalog pages using ?start=N&type=1 pattern.
        """
        all_urls = []
        page = await context.new_page()

        for page_num in range(MAX_PAGES):
            start = page_num * PAGE_SIZE
            # type=1 filters to Individual Test Solutions only
            url = f"{CATALOG_BASE}?start={start}&type=1"
            logger.info(f"Fetching catalog page {page_num + 1}: {url}")

            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await asyncio.sleep(2)

                page_urls = await self._extract_urls_from_page(page)
                logger.info(f"  Found {len(page_urls)} URLs on page {page_num + 1}")

                if not page_urls:
                    logger.info("  No URLs found — reached end of catalog")
                    break

                new_urls = [u for u in page_urls if u not in set(all_urls)]
                if not new_urls:
                    logger.info("  All URLs already seen — stopping pagination")
                    break

                all_urls.extend(new_urls)

            except Exception as e:
                logger.error(f"  Error fetching catalog page {page_num + 1}: {e}")
                break

            await asyncio.sleep(DELAY)

        await page.close()
        return list(dict.fromkeys(all_urls))  # deduplicate preserving order

    async def _extract_urls_from_page(self, page: Page) -> list[str]:
        """
        Extract all assessment detail URLs from the current catalog page.
        SHL renders a table with links to each assessment.
        """
        urls = []

        # Wait a bit for JS to render
        await asyncio.sleep(1)

        # Try multiple selectors — inspect the actual rendered HTML
        all_links = await page.query_selector_all("a")
        for link in all_links:
            try:
                href = await link.get_attribute("href") or ""
                # SHL detail pages are at /solutions/products/product-catalog/view/...
                if "/product-catalog/view/" in href:
                    full_url = normalize_url(href)
                    urls.append(full_url)
            except Exception:
                continue

        # Also try table rows specifically
        rows = await page.query_selector_all("tr")
        for row in rows:
            try:
                link = await row.query_selector("a")
                if link:
                    href = await link.get_attribute("href") or ""
                    if "/product-catalog/view/" in href:
                        full_url = normalize_url(href)
                        if full_url not in urls:
                            urls.append(full_url)
            except Exception:
                continue

        return list(dict.fromkeys(urls))

    def save(self, path: Path = OUTPUT_PATH):
        """Save scraped assessments to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.assessments, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(self.assessments)} assessments → {path}")

    def validate(self) -> bool:
        count = len(self.assessments)
        if count < 377:
            logger.warning(
                f"Only {count} assessments scraped (expected >= 377). "
                "The ?type=1&start=N pagination may have changed. "
                "Run python scripts/debug_scraper.py to inspect the page HTML."
            )
            return False
        logger.info(f"✓ Validation passed: {count} assessments (>= 377)")
        return True


async def run_scraper() -> list[dict]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    scraper = SHLCatalogScraper()
    assessments = await scraper.scrape_all()
    scraper.validate()
    scraper.save()
    return assessments


if __name__ == "__main__":
    asyncio.run(run_scraper()) 