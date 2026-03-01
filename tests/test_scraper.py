"""
Unit tests for scraper utilities and parsers.
Tests pure functions only — no live network calls.

Run with: pytest tests/test_scraper.py -v
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scraper.utils import (
    normalize_url,
    parse_duration,
    parse_yes_no,
    parse_test_type_codes,
    clean_text,
    TEST_TYPE_MAP,
)


class TestNormalizeUrl:
    def test_absolute_url_unchanged(self):
        url = "https://www.shl.com/product/test/"
        assert normalize_url(url) == "https://www.shl.com/product/test/"

    def test_relative_url_prepends_base(self):
        result = normalize_url("/solutions/products/test/")
        assert result.startswith("https://www.shl.com")

    def test_adds_trailing_slash(self):
        url = "https://www.shl.com/product"
        assert normalize_url(url).endswith("/")

    def test_empty_href_returns_empty(self):
        assert normalize_url("") == ""

    def test_none_href_returns_empty(self):
        assert normalize_url(None) == ""


class TestParseDuration:
    def test_standard_minutes_format(self):
        assert parse_duration("30 minutes") == 30

    def test_abbreviated_mins(self):
        assert parse_duration("Approximately 25 mins") == 25

    def test_range_takes_first_number(self):
        assert parse_duration("10-15 minutes") == 10

    def test_no_number_returns_zero(self):
        assert parse_duration("Variable duration") == 0

    def test_empty_string(self):
        assert parse_duration("") == 0

    def test_none_returns_zero(self):
        assert parse_duration(None) == 0


class TestParseYesNo:
    def test_yes_string(self):
        assert parse_yes_no("Yes") == "Yes"
        assert parse_yes_no("yes") == "Yes"
        assert parse_yes_no("YES") == "Yes"
        assert parse_yes_no("true") == "Yes"

    def test_no_string(self):
        assert parse_yes_no("No") == "No"
        assert parse_yes_no("no") == "No"
        assert parse_yes_no("false") == "No"

    def test_empty_returns_no(self):
        assert parse_yes_no("") == "No"
        assert parse_yes_no(None) == "No"


class TestParseTestTypeCodes:
    def test_single_valid_code(self):
        result = parse_test_type_codes(["K"])
        assert result == ["Knowledge & Skills"]

    def test_multiple_codes(self):
        result = parse_test_type_codes(["K", "P"])
        assert "Knowledge & Skills" in result
        assert "Personality & Behavior" in result

    def test_invalid_code_ignored(self):
        result = parse_test_type_codes(["X", "K"])
        assert result == ["Knowledge & Skills"]

    def test_empty_list_returns_unknown(self):
        result = parse_test_type_codes([])
        assert result == ["Unknown"]

    def test_all_valid_codes_covered(self):
        """All 8 test type codes should be mappable."""
        for code in ["A", "B", "C", "D", "E", "K", "P", "S"]:
            result = parse_test_type_codes([code])
            assert result != ["Unknown"], f"Code {code} should be mapped"


class TestCleanText:
    def test_strips_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"

    def test_normalizes_multiple_spaces(self):
        assert clean_text("hello   world") == "hello world"

    def test_normalizes_newlines(self):
        assert clean_text("hello\n\nworld") == "hello world"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none_returns_empty(self):
        assert clean_text(None) == ""
