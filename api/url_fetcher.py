"""
URL Fetcher
------------
Fetches job description text from a given URL.
Cleans HTML and returns plain text suitable for the recommendation pipeline.
"""

import logging
import re
from typing import Optional

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

TIMEOUT = 15  # seconds
MAX_TEXT_LENGTH = 5000  # truncate very long JDs


def fetch_jd_from_url(url: str) -> str:
    """
    Fetch and extract clean text from a job description URL.

    Args:
        url: HTTP/HTTPS URL to a job posting or description page.

    Returns:
        Cleaned plain text of the page. Empty string on failure.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        }

        response = httpx.get(
            url,
            headers=headers,
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            logger.warning(f"Unexpected content type from {url}: {content_type}")

        text = extract_text_from_html(response.text)
        logger.info(f"Fetched {len(text)} chars from URL: {url}")
        return text[:MAX_TEXT_LENGTH]

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching {url}: {e.response.status_code}")
        return ""
    except httpx.RequestError as e:
        logger.error(f"Request error fetching {url}: {e}")
        return ""
    except Exception as e:
        logger.error(f"Unexpected error fetching {url}: {e}")
        return ""


def extract_text_from_html(html: str) -> str:
    """
    Parse HTML and extract meaningful text content.
    Removes navigation, scripts, styles, headers, footers.
    """
    soup = BeautifulSoup(html, "lxml")

    # Remove boilerplate elements
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "advertisement", "noscript", "iframe"]):
        tag.decompose()

    # Remove hidden elements
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none")):
        tag.decompose()

    # Prioritize main content areas (common JD page structures)
    main_content_selectors = [
        "main",
        "article",
        "[class*='job-description']",
        "[class*='job-detail']",
        "[class*='description']",
        "[id*='description']",
        "[class*='content']",
        "section",
    ]

    text = ""
    for sel in main_content_selectors:
        el = soup.select_one(sel)
        if el:
            text = el.get_text(separator=" ", strip=True)
            if len(text) > 200:  # meaningful content found
                break

    if not text or len(text) < 100:
        # Fallback: use all body text
        body = soup.find("body")
        if body:
            text = body.get_text(separator=" ", strip=True)
        else:
            text = soup.get_text(separator=" ", strip=True)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
