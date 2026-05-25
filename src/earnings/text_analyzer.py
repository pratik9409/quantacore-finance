"""QuantaCore EarningsAlpha — Text Analyzer.

FinBERT-based sentiment and hedging language analysis on earnings
call transcripts.
"""

from __future__ import annotations

__all__ = ["EarningsTextAnalyzer"]

import re
from typing import Any

import numpy as np
from loguru import logger

from src.data.schemas import TextFeatures

_HEDGING_PHRASES = [
    "approximately",
    "we believe",
    "subject to",
    "we expect",
    "may",
    "could",
    "should",
    "if conditions permit",
    "potentially",
    "likely",
    "possibly",
    "in our view",
    "we anticipate",
    "it is possible",
    "we estimate",
    "to the extent",
    "depending on",
    "barring unforeseen",
]

_GUIDANCE_KEYWORDS = [
    "next year",
    "fy",
    "guidance",
    "outlook",
    "forecast",
    "target",
    "expect",
    "project",
    "anticipate",
    "looking ahead",
]


class EarningsTextAnalyzer:
    """Analyses earnings call transcript text for hedging and confidence signals.

    Loads FinBERT for sentiment scoring and uses rule-based hedging detection.
    """

    def __init__(self) -> None:
        self._finbert_pipeline: Any = None

    def _load_finbert(self) -> Any:
        """Lazy-load FinBERT sentiment pipeline."""
        if self._finbert_pipeline is None:
            try:
                from transformers import pipeline

                logger.info("Loading FinBERT model")
                self._finbert_pipeline = pipeline(
                    "sentiment-analysis",
                    model="ProsusAI/finbert",
                    device=-1,
                    truncation=True,
                    max_length=512,
                )
            except Exception as exc:
                logger.warning("FinBERT loading failed: {e}", e=exc)
                self._finbert_pipeline = None
        return self._finbert_pipeline

    def analyze(self, transcript_text: str) -> TextFeatures:
        """Analyse transcript for hedging, confidence, and consistency.

        Args:
            transcript_text: Full earnings call transcript text.

        Returns:
            TextFeatures with all computed NLP metrics.
        """
        logger.info("Analysing transcript text ({n} chars)", n=len(transcript_text))

        hedging_density = self._compute_hedging_density(transcript_text)
        guidance_confidence = self._compute_guidance_confidence(transcript_text)
        script_qa_consistency = self._compute_script_qa_consistency(transcript_text)
        neg_acceleration = self._compute_negative_acceleration(transcript_text)

        features = TextFeatures(
            hedging_density=round(hedging_density, 4),
            guidance_confidence=round(guidance_confidence, 4),
            script_qa_consistency=round(script_qa_consistency, 4),
            negative_language_acceleration=round(neg_acceleration, 4),
        )
        logger.info("Text features: {f}", f=features)
        return features

    def _compute_hedging_density(self, text: str) -> float:
        """Count hedging phrases per 100 words."""
        words = text.lower().split()
        total = len(words)
        if total == 0:
            return 0.0
        text_lower = text.lower()
        count = sum(text_lower.count(phrase) for phrase in _HEDGING_PHRASES)
        return count / total * 100.0

    def _compute_guidance_confidence(self, text: str) -> float:
        """FinBERT sentiment on guidance-specific sentences."""
        sentences = self._split_sentences(text)
        guidance_sents = [s for s in sentences if any(kw in s.lower() for kw in _GUIDANCE_KEYWORDS)]

        if not guidance_sents:
            return 0.5

        pipeline = self._load_finbert()
        if pipeline is None:
            return 0.5

        try:
            # Process in batches
            batch_size = 16
            scores: list[float] = []
            for i in range(0, len(guidance_sents), batch_size):
                batch = guidance_sents[i : i + batch_size]
                results = pipeline(batch)
                for r in results:
                    label = r["label"].lower()
                    score = r["score"]
                    if label == "positive":
                        scores.append(score)
                    elif label == "negative":
                        scores.append(1.0 - score)
                    else:
                        scores.append(0.5)

            return float(np.mean(scores)) if scores else 0.5
        except Exception as exc:
            logger.warning("Guidance confidence scoring failed: {e}", e=exc)
            return 0.5

    def _compute_script_qa_consistency(self, text: str) -> float:
        """Cosine similarity between scripted section and Q&A section."""
        midpoint = len(text) // 2
        scripted = text[:midpoint]
        qa = text[midpoint:]

        if not scripted or not qa:
            return 1.0

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = model.encode(
                [scripted[:2000], qa[:2000]],
                normalize_embeddings=True,
            )
            similarity = float(np.dot(embeddings[0], embeddings[1]))
            return similarity
        except Exception as exc:
            logger.warning("Script-QA consistency failed: {e}", e=exc)
            return 0.5

    def _compute_negative_acceleration(self, text: str) -> float:
        """Hedging density change: last 30% vs first 30% of transcript."""
        total_len = len(text)
        if total_len < 100:
            return 0.0
        first_30 = text[: int(total_len * 0.3)]
        last_30 = text[int(total_len * 0.7) :]

        first_density = self._compute_hedging_density(first_30)
        last_density = self._compute_hedging_density(last_30)

        return last_density - first_density

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]
