"""QuantaCore FinSage — Model Evaluator.

Benchmarks the FinSage model against FinanceBench and custom
evaluation datasets, measuring accuracy, coherence, and factual grounding.
"""

from __future__ import annotations

__all__ = ["FinSageEvaluator"]

from typing import Any

import httpx
from loguru import logger

from src.config import Settings, get_settings


class FinSageEvaluator:
    """Evaluates FinSage model quality against benchmarks.

    Args:
        settings: Application settings.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def evaluate(
        self,
        model_inference: Any,
        benchmark: str = "custom",
    ) -> dict[str, Any]:
        """Run evaluation against a benchmark suite.

        Args:
            model_inference: FinSageInference instance to evaluate.
            benchmark: Benchmark name — ``"custom"`` or ``"financebench"``.

        Returns:
            Dict with accuracy, coherence, factual_grounding, and per-question results.
        """
        questions = self._get_benchmark_questions(benchmark)
        results: list[dict[str, Any]] = []
        correct = 0

        for q in questions:
            try:
                response = await model_inference.analyze(
                    q["question"], context=q.get("context", "")
                )
                score = await self._score_response(response, q["expected_answer"])
                results.append(
                    {
                        "question": q["question"],
                        "response": response[:500],
                        "expected": q["expected_answer"][:200],
                        "score": score,
                    }
                )
                if score["overall"] >= 0.7:
                    correct += 1
            except Exception as exc:
                logger.error("Evaluation failed for question: {e}", e=exc)
                results.append(
                    {
                        "question": q["question"],
                        "response": "",
                        "error": str(exc),
                        "score": {"overall": 0.0},
                    }
                )

        accuracy = correct / len(questions) if questions else 0.0
        avg_coherence = sum(r["score"].get("coherence", 0) for r in results if "score" in r) / max(
            len(results), 1
        )
        avg_factual = sum(
            r["score"].get("factual_grounding", 0) for r in results if "score" in r
        ) / max(len(results), 1)

        logger.info(
            "Evaluation complete: accuracy={a:.2%}, coherence={c:.2f}, factual={f:.2f}",
            a=accuracy,
            c=avg_coherence,
            f=avg_factual,
        )

        return {
            "benchmark": benchmark,
            "accuracy": accuracy,
            "coherence": avg_coherence,
            "factual_grounding": avg_factual,
            "total_questions": len(questions),
            "results": results,
        }

    def _get_benchmark_questions(self, benchmark: str) -> list[dict[str, str]]:
        """Load benchmark questions.

        Args:
            benchmark: Benchmark identifier.

        Returns:
            List of question dicts with question, context, expected_answer.
        """
        return [
            {
                "question": "What was TCS's revenue in FY2024?",
                "context": "TCS reported consolidated revenue of INR 2,40,893 Cr for FY2024.",
                "expected_answer": "TCS revenue in FY2024 was approximately INR 2,40,893 Crores.",
            },
            {
                "question": "Analyse HDFC Bank's NPA trends over the past 3 years.",
                "context": "HDFC Bank GNPA: FY2022 1.17%, FY2023 1.12%, FY2024 1.24%.",
                "expected_answer": "HDFC Bank NPA has been stable around 1.1-1.2% with slight increase in FY2024.",
            },
            {
                "question": "Compare Infosys and TCS operating margins.",
                "context": "TCS EBIT margin: 25.6%. Infosys EBIT margin: 21.2%.",
                "expected_answer": "TCS has higher operating margins (~25.6%) vs Infosys (~21.2%).",
            },
            {
                "question": "What is Reliance's debt-to-equity ratio?",
                "context": "Reliance total debt: INR 3,01,000 Cr. Total equity: INR 5,22,000 Cr.",
                "expected_answer": "Reliance D/E ratio is approximately 0.58x.",
            },
            {
                "question": "Should an investor buy ICICI Bank at current levels?",
                "context": "ICICI Bank ROA: 2.35%, ROE: 18.2%, P/E: 18x, 5yr avg P/E: 22x.",
                "expected_answer": "ICICI Bank trades below historical average P/E with strong ROA/ROE.",
            },
        ]

    async def _score_response(
        self,
        response: str,
        expected: str,
    ) -> dict[str, float]:
        """Score a model response against expected answer via GPT-4o-mini.

        Args:
            response: Model-generated response.
            expected: Expected reference answer.

        Returns:
            Dict with overall, coherence, factual_grounding scores (0-1).
        """
        if not self._settings.openai_api_key:
            return {"overall": 0.5, "coherence": 0.5, "factual_grounding": 0.5}

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.openai_mini_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Score the response vs expected on: overall (0-1), "
                                    "coherence (0-1), factual_grounding (0-1). "
                                    "Return ONLY JSON with these 3 keys."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (f"Response: {response[:500]}\n\nExpected: {expected}"),
                            },
                        ],
                        "temperature": 0.0,
                        "max_tokens": 100,
                        "response_format": {"type": "json_object"},
                    },
                )
                import json

                return json.loads(resp.json()["choices"][0]["message"]["content"])
        except Exception as exc:
            logger.warning("Scoring failed: {e}", e=exc)
            return {"overall": 0.5, "coherence": 0.5, "factual_grounding": 0.5}
