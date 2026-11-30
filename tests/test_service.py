"""
test_service.py – Unit and integration tests for src.verification.service and retrieve.
"""

import pytest

from src.verification.retrieve import TfidfRetriever
from src.verification.service import analyze_claim


class TestAnalyzeClaimDemo:
    def test_valid_claim(self):
        result = analyze_claim("The Earth is round.")
        assert result.claim == "The Earth is round."
        assert result.verdict in {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.evidence, list)
        assert len(result.evidence) > 0
        assert result.explanation != ""
        assert result.model_used == "demo"

    def test_refute_keyword(self):
        result = analyze_claim("The moon landing was a hoax.")
        assert result.verdict == "REFUTES"

    def test_support_keyword(self):
        result = analyze_claim("Gravity causes objects to fall.")
        assert result.verdict == "SUPPORTS"

    def test_empty_claim_rejected(self):
        with pytest.raises(ValueError):
            analyze_claim("   ")


class TestTfidfRetriever:
    def test_retrieve_top_k(self):
        passages = [
            "Earth orbits the Sun every 365.25 days.",
            "Water boils at 100 degrees Celsius at standard pressure.",
            "Python is a popular programming language.",
        ]
        retriever = TfidfRetriever()
        retriever.index(passages)
        results = retriever.retrieve("Water boils at 100°C", top_k=2)
        assert len(results) == 2
        assert "Water boils" in results[0].text
        assert results[0].source == "tfidf"
