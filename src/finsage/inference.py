"""QuantaCore FinSage — Inference Engine.

Serves FinSage predictions, attempting to use the DPO fine-tuned
checkpoint first, falling back to GPT-4o with an analyst-style system prompt.
"""

from __future__ import annotations

__all__ = ["FinSageInference"]

from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger

from src.config import Settings, get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

_ANALYST_SYSTEM_PROMPT = (
    "You are a senior financial analyst at a tier-1 investment bank. "
    "Provide institutional-quality analysis with: specific data citations, "
    "quantitative reasoning, bull/bear case scenarios, and actionable conclusions. "
    "Never be vague. Structure your response with clear sections. "
    "Use precise financial metrics and compare against industry benchmarks."
)


class FinSageInference:
    """FinSage inference engine with checkpoint loading and GPT-4o fallback.

    Args:
        checkpoint_path: Path to DPO fine-tuned model checkpoint.
        settings: Application settings.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._checkpoint_path = checkpoint_path
        self._model: Any = None
        self._tokenizer: Any = None
        self._using_fallback = True

        if checkpoint_path and checkpoint_path.exists():
            self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        """Load the fine-tuned model from a checkpoint.

        Args:
            path: Path to the checkpoint directory.
        """
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info("Loading FinSage checkpoint from {p}", p=path)
            self._tokenizer = AutoTokenizer.from_pretrained(str(path))
            self._model = AutoModelForCausalLM.from_pretrained(
                str(path),
                device_map="auto",
            )
            self._using_fallback = False
            logger.info("FinSage checkpoint loaded successfully")
        except Exception as exc:
            logger.warning(
                "Failed to load checkpoint, using GPT-4o fallback: {e}",
                e=exc,
            )
            self._using_fallback = True

    async def analyze(
        self,
        query: str,
        context: str = "",
        stream: bool = False,
    ) -> str | AsyncGenerator[str, None]:
        """Generate financial analysis for a query.

        Args:
            query: The analysis question.
            context: Optional additional context from RAG.
            stream: Whether to stream the response.

        Returns:
            Analysis text (str) or async generator of chunks.
        """
        if self._using_fallback:
            logger.debug("Using GPT-4o fallback for analysis")
            return await self._analyze_with_openai(query, context, stream)
        else:
            logger.debug("Using fine-tuned FinSage model")
            return await self._analyze_with_checkpoint(query, context)

    async def _analyze_with_openai(
        self,
        query: str,
        context: str,
        stream: bool = False,
    ) -> str:
        """Generate analysis using GPT-4o as fallback.

        Args:
            query: Analysis question.
            context: RAG context.
            stream: Whether to stream (not implemented for simplicity).

        Returns:
            Generated analysis text.

        Raises:
            ConnectionError: If OpenAI API is unreachable.
        """
        user_content = query
        if context:
            user_content = f"Context:\n{context}\n\nQuestion: {query}"

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.openai_model,
                        "messages": [
                            {"role": "system", "content": _ANALYST_SYSTEM_PROMPT},
                            {"role": "user", "content": user_content},
                        ],
                        "temperature": 0.3,
                        "max_tokens": self._settings.finsage_max_tokens,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                analysis = data["choices"][0]["message"]["content"].strip()
                logger.info(
                    "GPT-4o analysis generated ({n} chars)",
                    n=len(analysis),
                )
                return analysis

        except httpx.HTTPStatusError as exc:
            logger.error("OpenAI API error: {s}", s=exc.response.status_code)
            raise ConnectionError(f"OpenAI API returned {exc.response.status_code}") from exc
        except httpx.TimeoutException as exc:
            logger.error("OpenAI API timeout during analysis")
            raise ConnectionError("OpenAI API timeout") from exc

    async def _analyze_with_checkpoint(
        self,
        query: str,
        context: str,
    ) -> str:
        """Generate analysis using the fine-tuned model.

        Args:
            query: Analysis question.
            context: RAG context.

        Returns:
            Generated analysis text.
        """
        import torch

        prompt = f"<s>[INST] {_ANALYST_SYSTEM_PROMPT}\n\n"
        if context:
            prompt += f"Context: {context}\n\n"
        prompt += f"Question: {query} [/INST]"

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._settings.finsage_max_tokens,
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._settings.finsage_max_tokens,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
            )

        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        logger.info("FinSage checkpoint analysis generated ({n} chars)", n=len(response))
        return response.strip()

    @property
    def model_identifier(self) -> str:
        """Return identifier of the active model."""
        if self._using_fallback:
            return f"openai/{self._settings.openai_model}"
        return f"finsage/{self._settings.hf_finsage_model}"

    @property
    def is_using_fallback(self) -> bool:
        """Whether the engine is using GPT-4o fallback."""
        return self._using_fallback
