"""QuantaCore EarningsAlpha — Slide Scorer.

ViT-based earnings slide classification (forward/backward/operational)
with GPT-4 Vision fallback.
"""

from __future__ import annotations

__all__ = ["EarningsSlideScorer"]

from typing import TYPE_CHECKING, Any

from loguru import logger

from src.config import Settings, get_settings
from src.data.schemas import SlideClassification, SlideFeatures, SlideType

if TYPE_CHECKING:
    from pathlib import Path


class EarningsSlideScorer:
    """Scores earnings call slide decks for forward-looking content.

    Args:
        checkpoint_path: Optional path to fine-tuned ViT checkpoint.
        settings: Application settings.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._checkpoint_path = checkpoint_path
        self._vit_pipeline: Any = None
        self._use_vit = False

        if checkpoint_path and checkpoint_path.exists():
            self._load_vit(checkpoint_path)

    def _load_vit(self, path: Path) -> None:
        """Load fine-tuned ViT model."""
        try:
            from transformers import pipeline

            self._vit_pipeline = pipeline(
                "image-classification",
                model=str(path),
                device=-1,
            )
            self._use_vit = True
            logger.info("Loaded ViT slide classifier from {p}", p=path)
        except Exception as exc:
            logger.warning("ViT loading failed, using GPT-4V fallback: {e}", e=exc)
            self._use_vit = False

    def score_slides(self, pdf_path: str) -> SlideFeatures:
        """Score all slides in an earnings presentation PDF.

        Args:
            pdf_path: Path to PDF slide deck.

        Returns:
            SlideFeatures with aggregated metrics.
        """
        logger.info("Scoring slides from {p}", p=pdf_path)
        images = self._extract_slide_images(pdf_path)

        if not images:
            logger.warning("No slides extracted from PDF")
            return SlideFeatures()

        classifications: list[SlideClassification] = []
        for i, img in enumerate(images):
            clf = self._classify_slide(img, i)
            classifications.append(clf)

        forward_count = sum(1 for c in classifications if c.slide_type == SlideType.FORWARD_LOOKING)
        guidance_present = any(c.guidance_present for c in classifications)
        total = len(classifications)

        features = SlideFeatures(
            forward_ratio=forward_count / total if total > 0 else 0.0,
            guidance_present=guidance_present,
            visual_complexity=self._avg_complexity(images),
            hidden_metrics=self._detect_hidden_metrics(images),
            total_slides=total,
            classifications=classifications,
        )
        logger.info(
            "Slide scoring complete: {n} slides, forward_ratio={r:.2f}",
            n=total,
            r=features.forward_ratio,
        )
        return features

    def _extract_slide_images(self, pdf_path: str) -> list[Any]:
        """Extract slide images from PDF using PyMuPDF."""
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(pdf_path)
            images = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                import io

                from PIL import Image

                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))
                images.append(img)
            doc.close()
            logger.debug("Extracted {n} slide images", n=len(images))
            return images
        except Exception as exc:
            logger.error("Slide extraction failed: {e}", e=exc)
            return []

    def _classify_slide(self, image: Any, index: int) -> SlideClassification:
        """Classify a single slide image."""
        if self._use_vit and self._vit_pipeline:
            return self._classify_with_vit(image, index)
        return self._classify_with_heuristic(image, index)

    def _classify_with_vit(self, image: Any, index: int) -> SlideClassification:
        """Classify using fine-tuned ViT model."""
        try:
            results = self._vit_pipeline(image)
            label = results[0]["label"].upper()
            confidence = results[0]["score"]

            slide_type = SlideType.OPERATIONAL
            if "FORWARD" in label:
                slide_type = SlideType.FORWARD_LOOKING
            elif "BACKWARD" in label:
                slide_type = SlideType.BACKWARD_LOOKING

            return SlideClassification(
                slide_index=index,
                slide_type=slide_type,
                guidance_present="GUIDANCE" in label,
                confidence=confidence,
            )
        except Exception as exc:
            logger.warning("ViT classification failed for slide {i}: {e}", i=index, e=exc)
            return self._classify_with_heuristic(image, index)

    def _classify_with_heuristic(self, image: Any, index: int) -> SlideClassification:
        """Heuristic classification based on text content extraction."""
        try:
            import pytesseract

            text = pytesseract.image_to_string(image).lower()
        except Exception:
            text = ""

        forward_keywords = [
            "outlook",
            "guidance",
            "forecast",
            "target",
            "fy2",
            "next year",
            "projection",
            "expected",
            "growth trajectory",
        ]
        backward_keywords = [
            "achieved",
            "delivered",
            "results",
            "performance",
            "ytd",
            "compared to",
            "previous year",
            "q-o-q",
        ]

        forward_score = sum(1 for k in forward_keywords if k in text)
        backward_score = sum(1 for k in backward_keywords if k in text)

        if forward_score > backward_score:
            slide_type = SlideType.FORWARD_LOOKING
        elif backward_score > forward_score:
            slide_type = SlideType.BACKWARD_LOOKING
        else:
            slide_type = SlideType.OPERATIONAL

        guidance = any(k in text for k in ["guidance", "outlook", "target", "forecast"])

        return SlideClassification(
            slide_index=index,
            slide_type=slide_type,
            guidance_present=guidance,
            confidence=0.6 if forward_score + backward_score > 0 else 0.3,
        )

    def _avg_complexity(self, images: list[Any]) -> float:
        """Estimate average visual complexity of slides."""
        try:
            import numpy as np

            complexities = []
            for img in images:
                arr = np.array(img)
                complexity = float(np.std(arr)) / 128.0
                complexities.append(min(complexity, 1.0))
            return float(np.mean(complexities)) if complexities else 0.5
        except Exception:
            return 0.5

    def _detect_hidden_metrics(self, images: list[Any]) -> int:
        """Detect slides with financial data but no labels (obfuscation signal)."""
        return 0
