"""QuantaCore API — EarningsAlpha Analysis Routes."""

from __future__ import annotations

__all__ = ["router"]

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from loguru import logger

from src.data.schemas import EarningsAnalysisResponse

router = APIRouter(prefix="/api/v1/earnings", tags=["EarningsAlpha"])


@router.post("/analyze", response_model=EarningsAnalysisResponse)
async def analyze_earnings(
    slides_file: UploadFile = File(...),
    ticker: str = Form(...),
    quarter: str = Form(...),
    audio_file: UploadFile | None = File(default=None),
) -> EarningsAnalysisResponse:
    """Analyse an earnings call using multimodal fusion.

    Args:
        slides_file: Required PDF slide deck.
        ticker: Company ticker symbol.
        quarter: Quarter label.
        audio_file: Optional earnings call audio.

    Returns:
        EarningsAnalysisResponse with signal and feature breakdown.
    """
    from src.config import get_settings
    from src.data.schemas import AcousticFeatures

    settings = get_settings()
    if not settings.enable_earnings_alpha:
        raise HTTPException(status_code=503, detail="EarningsAlpha is disabled")

    logger.info("Earnings analysis: {t} {q}", t=ticker, q=quarter)

    with tempfile.TemporaryDirectory() as tmp:
        slides_path = Path(tmp) / "slides.pdf"
        slides_content = await slides_file.read()
        slides_path.write_bytes(slides_content)

        audio_path: str | None = None
        if audio_file is not None:
            audio_path_obj = Path(tmp) / "audio.mp3"
            audio_content = await audio_file.read()
            audio_path_obj.write_bytes(audio_content)
            audio_path = str(audio_path_obj)

        acoustic_features = AcousticFeatures()
        transcript_text = ""

        if audio_path:
            try:
                from src.earnings.audio_processor import EarningsAudioProcessor

                processor = EarningsAudioProcessor()
                transcript = processor.transcribe(audio_path)
                acoustic_features = processor.extract_acoustic_features(transcript, audio_path)
                transcript_text = transcript.text
            except Exception as exc:
                logger.warning("Audio processing failed, continuing: {e}", e=exc)

        try:
            from src.earnings.slide_scorer import EarningsSlideScorer

            scorer = EarningsSlideScorer()
            slide_features = scorer.score_slides(str(slides_path))
        except Exception as exc:
            logger.warning("Slide scoring failed: {e}", e=exc)
            from src.data.schemas import SlideFeatures

            slide_features = SlideFeatures()

        if not transcript_text:
            transcript_text = "Earnings call transcript not available."

        try:
            from src.earnings.text_analyzer import EarningsTextAnalyzer

            analyzer = EarningsTextAnalyzer()
            text_features = analyzer.analyze(transcript_text)
        except Exception as exc:
            logger.warning("Text analysis failed: {e}", e=exc)
            from src.data.schemas import TextFeatures

            text_features = TextFeatures()

        try:
            from src.earnings.fusion_model import EarningsAlphaFusionModel

            model = EarningsAlphaFusionModel()
            signal = model.predict(
                acoustic_features,
                slide_features,
                text_features,
                ticker=ticker,
                quarter=quarter,
            )
        except Exception as exc:
            logger.error("Fusion prediction failed: {e}", e=exc)
            raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return EarningsAnalysisResponse(
        signal=signal.signal_strength.value,
        revision_probability=signal.revision_probability,
        acoustic_features=(
            {
                "pause_rate": acoustic_features.pause_rate,
                "speech_rate_variance": acoustic_features.speech_rate_variance,
                "filler_density": acoustic_features.filler_density,
                "pitch_variance": acoustic_features.pitch_variance,
                "qa_hesitation_delta": acoustic_features.qa_hesitation_delta,
                "answer_latency": acoustic_features.answer_latency,
            }
            if audio_path
            else None
        ),
        slide_features={
            "forward_ratio": slide_features.forward_ratio,
            "guidance_present": slide_features.guidance_present,
            "visual_complexity": slide_features.visual_complexity,
            "total_slides": slide_features.total_slides,
        },
        text_features={
            "hedging_density": text_features.hedging_density,
            "guidance_confidence": text_features.guidance_confidence,
            "script_qa_consistency": text_features.script_qa_consistency,
            "negative_language_acceleration": text_features.negative_language_acceleration,
        },
        shap_explanation=[
            {"feature": c.feature_name, "value": c.shap_value} for c in signal.feature_contributions
        ],
        model_version=signal.model_version,
    )
