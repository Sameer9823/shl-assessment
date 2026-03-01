"""
Utility helpers for the scraper: URL normalization, retry logic, rate limiting.
"""

import asyncio
import logging
import re
import time
from functools import wraps
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

SHL_BASE = "https://www.shl.com"

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def normalize_url(href: str, base: str = SHL_BASE) -> str:
    """Convert relative href to absolute SHL URL."""
    if not href:
        return ""
    if href.startswith("http"):
        return href.rstrip("/") + "/"
    return urljoin(base, href).rstrip("/") + "/"


def parse_duration(text: str) -> int:
    """
    Extract integer minute duration from strings like:
    '30 minutes', 'Approximately 25 mins', '10-15 minutes' → returns first number found.
    Returns 0 if not found.
    """
    if not text:
        return 0
    numbers = re.findall(r"\d+", text)
    if numbers:
        return int(numbers[0])
    return 0


def parse_yes_no(text: str) -> str:
    """Normalize Yes/No fields."""
    if not text:
        return "No"
    cleaned = text.strip().lower()
    if cleaned in ("yes", "true", "1", "y"):
        return "Yes"
    return "No"


def parse_test_type_codes(badge_texts: list[str]) -> list[str]:
    """
    Given a list of badge letter strings (e.g. ['K', 'P', 'A']),
    return the list of full test type names.
    """
    result = []
    for badge in badge_texts:
        code = badge.strip().upper()
        if code in TEST_TYPE_MAP:
            result.append(TEST_TYPE_MAP[code])
    return result if result else ["Unknown"]


def retry_async(max_retries: int = 3, delay: float = 2.0):
    """Decorator for async functions with retry logic."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            last_exc = None
            for attempt in range(1, max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        f"[Retry {attempt}/{max_retries}] {func.__name__} failed: {exc}"
                    )
                    await asyncio.sleep(delay * attempt)
            raise last_exc
        return wrapper
    return decorator


def clean_text(text: str) -> str:
    """Strip excess whitespace and normalize newlines."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()
