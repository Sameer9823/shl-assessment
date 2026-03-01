"""
Parses a single SHL assessment detail page to extract all required fields.
Works on a Playwright Page object already navigated to the assessment URL.
"""

import logging
from typing import Optional

from playwright.async_api import Page

from scraper.utils import (
    clean_text,
    parse_duration,
    parse_yes_no,
    parse_test_type_codes,
    TEST_TYPE_MAP,
)

logger = logging.getLogger(__name__)


async def parse_detail_page(page: Page, url: str) -> dict:
    """
    Extract structured data from a single SHL assessment detail page.

    Returns a dict with keys:
        name, url, description, test_type, test_type_codes,
        duration, adaptive_support, remote_support
    """
    result = {
        "name": "",
        "url": url,
        "description": "",
        "test_type": [],
        "test_type_codes": [],
        "duration": 0,
        "adaptive_support": "No",
        "remote_support": "No",
    }

    try:
        # --- Name ---
        name_selectors = [
            "h1.product-title",
            "h1",
            ".hero-title",
            ".product-hero h1",
            "title",
        ]
        for sel in name_selectors:
            el = await page.query_selector(sel)
            if el:
                text = await el.inner_text()
                if text and len(text.strip()) > 2:
                    result["name"] = clean_text(text)
                    break

        # --- Description ---
        desc_selectors = [
            ".product-description",
            ".product-overview p",
            ".overview-text",
            "meta[name='description']",
            ".hero-description",
            "section.overview p",
            "div.field-description p",
        ]
        for sel in desc_selectors:
            el = await page.query_selector(sel)
            if el:
                if sel.startswith("meta"):
                    text = await el.get_attribute("content")
                else:
                    text = await el.inner_text()
                if text and len(text.strip()) > 20:
                    result["description"] = clean_text(text)
                    break

        # If no description found, grab first long paragraph
        if not result["description"]:
            paragraphs = await page.query_selector_all("p")
            for p in paragraphs:
                text = await p.inner_text()
                if text and len(text.strip()) > 80:
                    result["description"] = clean_text(text)
                    break

        # --- Test Type Badges ---
        badge_codes = []

        # Strategy 1: look for badge elements with single letter
        badge_selectors = [
            ".test-type-badge",
            ".badge",
            "[class*='test-type']",
            "[class*='badge']",
            ".product-type-icon",
        ]
        for sel in badge_selectors:
            badges = await page.query_selector_all(sel)
            for badge in badges:
                text = await badge.inner_text()
                code = text.strip().upper()
                if code in TEST_TYPE_MAP:
                    badge_codes.append(code)
            if badge_codes:
                break

        # Strategy 2: look for full test type names in the page text
        if not badge_codes:
            full_text = await page.inner_text("body")
            for code, name in TEST_TYPE_MAP.items():
                if name.lower() in full_text.lower():
                    badge_codes.append(code)

        result["test_type_codes"] = list(set(badge_codes))
        result["test_type"] = parse_test_type_codes(badge_codes)

        # --- Duration ---
        duration_selectors = [
            ".assessment-duration",
            "[class*='duration']",
            "[class*='time']",
            ".product-details",
        ]
        for sel in duration_selectors:
            el = await page.query_selector(sel)
            if el:
                text = await el.inner_text()
                dur = parse_duration(text)
                if dur > 0:
                    result["duration"] = dur
                    break

        # Fallback: search page text for duration pattern
        if result["duration"] == 0:
            body_text = await page.inner_text("body")
            import re
            match = re.search(r"(\d+)\s*(?:minutes?|mins?)", body_text, re.IGNORECASE)
            if match:
                result["duration"] = int(match.group(1))

        # --- Adaptive Support ---
        adaptive_selectors = [
            "[class*='adaptive']",
            ".adaptive-testing",
            ".product-features",
        ]
        for sel in adaptive_selectors:
            el = await page.query_selector(sel)
            if el:
                text = await el.inner_text()
                if "adaptive" in text.lower():
                    result["adaptive_support"] = "Yes"
                    break

        # Text search fallback
        if result["adaptive_support"] == "No":
            body = await page.inner_text("body")
            if "adaptive" in body.lower():
                result["adaptive_support"] = "Yes"

        # --- Remote Support ---
        remote_selectors = [
            "[class*='remote']",
            ".remote-testing",
            ".delivery-mode",
        ]
        for sel in remote_selectors:
            el = await page.query_selector(sel)
            if el:
                text = await el.inner_text()
                if "remote" in text.lower():
                    result["remote_support"] = "Yes"
                    break

        if result["remote_support"] == "No":
            body = await page.inner_text("body")
            if "remote" in body.lower() or "online" in body.lower():
                result["remote_support"] = "Yes"

    except Exception as e:
        logger.error(f"Error parsing detail page {url}: {e}")

    return result
