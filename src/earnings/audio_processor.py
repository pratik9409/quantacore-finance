"""QuantaCore EarningsAlpha — Audio Processor.

Whisper transcription and acoustic feature extraction from earnings calls.
"""

from __future__ import annotations

__all__ = ["EarningsAudioProcessor"]

import re
from typing import Any

from loguru import logger

from src.data.schemas import AcousticFeatures, WhisperSegment, WhisperTranscript

_FILLER_PATTERNS = re.compile(
    r"\b(um|uh|you know|I mean|like|basically|actually|sort of|kind of)\b",
    re.IGNORECASE,
)


class EarningsAudioProcessor:
    """Processes earnings call audio for transcription and acoustic features.

    Extracts Whisper transcriptions and computes acoustic features that signal
    management confidence/stress.
    """

    def __init__(self) -> None:
        self._whisper_model: Any = None

    def _load_whisper(self) -> Any:
        """Lazy-load the Whisper model."""
        if self._whisper_model is None:
            import whisper

            logger.info("Loading Whisper model (base)")
            self._whisper_model = whisper.load_model("base")
        return self._whisper_model

    def transcribe(self, audio_path: str) -> WhisperTranscript:
        """Transcribe audio using OpenAI Whisper.

        Args:
            audio_path: Path to audio file.

        Returns:
            WhisperTranscript with full text and segments.
        """
        logger.info("Transcribing audio: {p}", p=audio_path)
        model = self._load_whisper()

        result = model.transcribe(audio_path, fp16=False)

        segments = [
            WhisperSegment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
            )
            for seg in result.get("segments", [])
        ]

        duration = segments[-1].end if segments else 0.0

        transcript = WhisperTranscript(
            text=result["text"],
            segments=segments,
            language=result.get("language", "en"),
            duration_seconds=duration,
        )
        logger.info(
            "Transcription complete: {n} segments, {d:.0f}s",
            n=len(segments),
            d=duration,
        )
        return transcript

    def extract_acoustic_features(
        self,
        transcript: WhisperTranscript,
        audio_path: str,
    ) -> AcousticFeatures:
        """Extract acoustic features signalling management confidence.

        Args:
            transcript: Whisper transcription result.
            audio_path: Path to audio file for librosa analysis.

        Returns:
            AcousticFeatures with all computed metrics.
        """
        logger.info("Extracting acoustic features from {p}", p=audio_path)

        pause_rate = self._compute_pause_rate(transcript)
        speech_rate_var = self._compute_speech_rate_variance(transcript)
        filler_density = self._compute_filler_density(transcript)
        pitch_variance = self._compute_pitch_variance(audio_path)
        qa_delta = self._compute_qa_hesitation_delta(transcript)
        answer_latency = self._compute_answer_latency(transcript)

        features = AcousticFeatures(
            pause_rate=round(pause_rate, 4),
            speech_rate_variance=round(speech_rate_var, 4),
            filler_density=round(filler_density, 4),
            pitch_variance=round(pitch_variance, 4),
            qa_hesitation_delta=round(qa_delta, 4),
            answer_latency=round(answer_latency, 4),
        )
        logger.info("Acoustic features extracted: {f}", f=features)
        return features

    def _compute_pause_rate(self, transcript: WhisperTranscript) -> float:
        """Count pauses >0.5s per minute of speech."""
        if len(transcript.segments) < 2:
            return 0.0
        pauses = 0
        for i in range(1, len(transcript.segments)):
            gap = transcript.segments[i].start - transcript.segments[i - 1].end
            if gap > 0.5:
                pauses += 1
        duration_min = transcript.duration_seconds / 60.0
        return pauses / max(duration_min, 0.01)

    def _compute_speech_rate_variance(self, transcript: WhisperTranscript) -> float:
        """Compute std-dev of words-per-minute across 30s windows."""
        import numpy as np

        if not transcript.segments:
            return 0.0
        window_wpm: list[float] = []
        window_start = 0.0
        window_words = 0
        for seg in transcript.segments:
            if seg.start - window_start >= 30.0:
                minutes = (seg.start - window_start) / 60.0
                if minutes > 0:
                    window_wpm.append(window_words / minutes)
                window_start = seg.start
                window_words = 0
            window_words += len(seg.text.split())
        if len(window_wpm) < 2:
            return 0.0
        return float(np.std(window_wpm))

    def _compute_filler_density(self, transcript: WhisperTranscript) -> float:
        """Count filler words per 100 words."""
        text = transcript.text
        total_words = len(text.split())
        if total_words == 0:
            return 0.0
        fillers = len(_FILLER_PATTERNS.findall(text))
        return fillers / total_words * 100.0

    def _compute_pitch_variance(self, audio_path: str) -> float:
        """Compute spectral centroid variance as voice stress proxy."""
        try:
            import librosa
            import numpy as np

            y, sr = librosa.load(audio_path, sr=22050, duration=300)
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            return float(np.std(centroid))
        except Exception as exc:
            logger.warning("Pitch variance computation failed: {e}", e=exc)
            return 0.0

    def _compute_qa_hesitation_delta(self, transcript: WhisperTranscript) -> float:
        """Compare pause rates between scripted section and Q&A."""
        if len(transcript.segments) < 10:
            return 0.0
        midpoint = len(transcript.segments) // 2
        scripted = WhisperTranscript(
            text="",
            segments=transcript.segments[:midpoint],
            duration_seconds=transcript.segments[midpoint - 1].end,
        )
        qa = WhisperTranscript(
            text="",
            segments=transcript.segments[midpoint:],
            duration_seconds=transcript.duration_seconds - scripted.duration_seconds,
        )
        return self._compute_pause_rate(qa) - self._compute_pause_rate(scripted)

    def _compute_answer_latency(self, transcript: WhisperTranscript) -> float:
        """Average seconds before response after question-like segments."""
        import numpy as np

        latencies: list[float] = []
        for i in range(len(transcript.segments) - 1):
            if transcript.segments[i].text.strip().endswith("?"):
                gap = transcript.segments[i + 1].start - transcript.segments[i].end
                latencies.append(gap)
        return float(np.mean(latencies)) if latencies else 0.0
