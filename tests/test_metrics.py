"""
Unit tests for evaluation metrics.
Run with: pytest tests/test_metrics.py -v
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.metrics import recall_at_k, precision_at_k, mean_recall_at_k, normalize_url


class TestRecallAtK:
    def test_perfect_recall(self):
        predicted = ["url1", "url2", "url3"]
        relevant = ["url1", "url2", "url3"]
        assert recall_at_k(predicted, relevant, k=10) == 1.0

    def test_zero_recall(self):
        predicted = ["url4", "url5"]
        relevant = ["url1", "url2", "url3"]
        assert recall_at_k(predicted, relevant, k=10) == 0.0

    def test_partial_recall(self):
        predicted = ["url1", "url4", "url5"]
        relevant = ["url1", "url2", "url3", "url4"]
        # hits = 2 (url1, url4), total relevant = 4
        assert recall_at_k(predicted, relevant, k=10) == 0.5

    def test_cutoff_k_respected(self):
        predicted = ["url4", "url5", "url1"]  # url1 is at rank 3
        relevant = ["url1"]
        assert recall_at_k(predicted, relevant, k=2) == 0.0   # url1 not in top 2
        assert recall_at_k(predicted, relevant, k=3) == 1.0   # url1 in top 3

    def test_empty_relevant(self):
        predicted = ["url1"]
        relevant = []
        assert recall_at_k(predicted, relevant, k=10) == 0.0

    def test_url_normalization(self):
        # Trailing slash and case should not matter
        predicted = ["https://www.shl.com/test/", "URL2"]
        relevant = ["https://www.shl.com/test", "url2"]
        assert recall_at_k(predicted, relevant, k=10) == 1.0


class TestPrecisionAtK:
    def test_full_precision(self):
        predicted = ["url1", "url2"]
        relevant = ["url1", "url2", "url3"]
        assert precision_at_k(predicted, relevant, k=2) == 1.0

    def test_zero_precision(self):
        predicted = ["url4", "url5"]
        relevant = ["url1", "url2"]
        assert precision_at_k(predicted, relevant, k=2) == 0.0

    def test_partial_precision(self):
        predicted = ["url1", "url4", "url5", "url2"]
        relevant = ["url1", "url2"]
        # 2 hits in top 4 → 2/4 = 0.5
        assert precision_at_k(predicted, relevant, k=4) == 0.5


class TestMeanRecallAtK:
    def test_mean_calculation(self):
        predictions = {
            "query1": ["url1", "url2"],
            "query2": ["url3"],
        }
        ground_truth = {
            "query1": ["url1"],   # recall = 1.0
            "query2": ["url4"],   # recall = 0.0
        }
        result = mean_recall_at_k(predictions, ground_truth, k=10)
        assert result == 0.5

    def test_all_correct(self):
        predictions = {"q1": ["a", "b"], "q2": ["c"]}
        ground_truth = {"q1": ["a"], "q2": ["c"]}
        assert mean_recall_at_k(predictions, ground_truth, k=10) == 1.0

    def test_missing_query(self):
        predictions = {}
        ground_truth = {"q1": ["url1"]}
        assert mean_recall_at_k(predictions, ground_truth, k=10) == 0.0


class TestNormalizeUrl:
    def test_strips_trailing_slash(self):
        assert normalize_url("https://example.com/page/") == "https://example.com/page"

    def test_lowercases(self):
        assert normalize_url("HTTPS://EXAMPLE.COM") == "https://example.com"

    def test_empty_string(self):
        assert normalize_url("") == ""
