"""QuantaCore Financial Intelligence Platform — Shared Data Schemas.

This module defines **all** shared data models used across every subsystem.
Models use Pydantic ``BaseModel`` for API-facing types and ``dataclass`` for
internal pipeline types.  Every field carries a type annotation and docstring
so downstream consumers have zero ambiguity about shape or semantics.
"""

from __future__ import annotations

__all__ = [
    "CompanyFundamentals",
    "TemporalFact",
    "CompanyNode",
    "LeadershipChange",
    "CorporateAction",
    "AcousticFeatures",
    "SlideFeatures",
    "TextFeatures",
    "EarningsSignal",
    "MAReport",
    "BacktestResult",
    "RAGQueryRequest",
    "RAGQueryResponse",
    "FinSageRequest",
    "FinSageResponse",
    "CrewEvaluationRequest",
    "CrewEvaluationResponse",
    "EarningsAnalysisResponse",
    "HealthResponse",
    "IngestRequest",
    "WhisperTranscript",
    "WhisperSegment",
    "SlideClassification",
    "FeatureContribution",
    "SynergyBreakdown",
    "ValuationRange",
    "RegulatoryAssessment",
    "DealStructure",
    "AgentOutput",
]

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# ============================================================================
# Enumerations
# ============================================================================


class SlideType(str, Enum):
    """Classification label for an earnings call slide."""

    FORWARD_LOOKING = "FORWARD_LOOKING"
    BACKWARD_LOOKING = "BACKWARD_LOOKING"
    OPERATIONAL = "OPERATIONAL"


class SignalStrength(str, Enum):
    """Qualitative strength of an EarningsAlpha signal."""

    STRONG_BEARISH = "STRONG_BEARISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"
    BULLISH = "BULLISH"
    STRONG_BULLISH = "STRONG_BULLISH"


class ChangeType(str, Enum):
    """Type of leadership change event."""

    APPOINTMENT = "appointment"
    RESIGNATION = "resignation"
    RETIREMENT = "retirement"


class RiskLevel(str, Enum):
    """Risk severity classification for regulatory assessment."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


# ============================================================================
# Knowledge Graph Schemas
# ============================================================================


@dataclass
class TemporalFact:
    """A single financial fact anchored in time.

    Attributes:
        company: Human-readable company name (e.g. ``"Tata Consultancy Services"``).
        ticker: Exchange ticker symbol (e.g. ``"TCS.NS"``).
        metric_type: Canonical metric name (e.g. ``"Revenue"``, ``"EBITDA"``).
        value: Numeric value of the metric.
        unit: Unit of measurement (e.g. ``"INR_Cr"``, ``"percent"``).
        fiscal_year: Fiscal year label (e.g. ``"FY2023"``).
        valid_from: ISO-8601 date when this fact became valid.
        valid_to: ISO-8601 date when this fact was superseded (or ``None``).
        source_document: Provenance — filing name / URL.
        confidence: Model or extraction confidence in ``[0, 1]``.
    """

    company: str
    ticker: str
    metric_type: str
    value: float
    unit: str
    fiscal_year: str
    valid_from: str
    valid_to: str | None = None
    source_document: str = ""
    confidence: float = 1.0


@dataclass
class CompanyNode:
    """Graph node representing a listed company.

    Attributes:
        ticker: Exchange ticker symbol.
        name: Full legal company name.
        sector: GICS / BSE sector classification.
        market_cap: Market capitalisation in INR Crores (can be ``None``).
        listing_exchange: Primary exchange (e.g. ``"NSE"``, ``"BSE"``).
    """

    ticker: str
    name: str
    sector: str
    market_cap: float | None = None
    listing_exchange: str = "NSE"


@dataclass
class LeadershipChange:
    """Record of a C-suite leadership change.

    Attributes:
        company: Company name.
        ticker: Exchange ticker.
        role: Executive role (CEO / CFO / MD / etc.).
        person_name: Full name of the individual.
        effective_date: ISO-8601 date when the change takes effect.
        departure_date: ISO-8601 date of departure (``None`` if current).
        change_type: Nature of the change — appointment, resignation, retirement.
    """

    company: str
    ticker: str
    role: str
    person_name: str
    effective_date: str
    departure_date: str | None = None
    change_type: ChangeType = ChangeType.APPOINTMENT


# ============================================================================
# Financial Data Schemas
# ============================================================================


@dataclass
class CompanyFundamentals:
    """Structured snapshot of a company's financial fundamentals.

    All monetary values are denominated in INR Crores unless stated otherwise.
    Fields may be ``None`` when the underlying data source does not provide them.

    Attributes:
        ticker: Exchange ticker symbol.
        name: Company name.
        sector: Sector classification.
        market_cap: Market capitalisation.
        revenue: Total revenue.
        ebitda: Earnings Before Interest, Taxes, Depreciation, Amortisation.
        net_income: Net income / PAT.
        free_cash_flow: Free cash flow.
        total_debt: Total debt outstanding.
        total_equity: Total shareholder equity.
        enterprise_value: Enterprise value.
        eps: Earnings per share (INR).
        roce: Return on capital employed (%).
        roe: Return on equity (%).
        npa_ratio: Non-performing asset ratio (banks only, %).
        gross_margin: Gross margin (%).
        ebitda_margin: EBITDA margin (%).
        pe_ratio: Price-to-earnings ratio.
        ev_ebitda: EV / EBITDA multiple.
        ev_revenue: EV / Revenue multiple.
        dividend_yield: Trailing dividend yield (%).
        beta: 2-year beta vs benchmark.
        fiscal_year: Fiscal year label.
        as_of_date: Date when this snapshot was captured.
        currency: Currency code.
        employee_count: Total headcount (can be ``None``).
    """

    ticker: str
    name: str = ""
    sector: str = ""
    market_cap: float | None = None
    revenue: float | None = None
    ebitda: float | None = None
    net_income: float | None = None
    free_cash_flow: float | None = None
    total_debt: float | None = None
    total_equity: float | None = None
    enterprise_value: float | None = None
    eps: float | None = None
    roce: float | None = None
    roe: float | None = None
    npa_ratio: float | None = None
    gross_margin: float | None = None
    ebitda_margin: float | None = None
    pe_ratio: float | None = None
    ev_ebitda: float | None = None
    ev_revenue: float | None = None
    dividend_yield: float | None = None
    beta: float | None = None
    fiscal_year: str = ""
    as_of_date: str = ""
    currency: str = "INR"
    employee_count: int | None = None


@dataclass
class CorporateAction:
    """Record of a corporate action (dividend, split, buyback).

    Attributes:
        ticker: Exchange ticker symbol.
        action_type: Type of action — ``"dividend"``, ``"split"``, ``"buyback"``.
        ex_date: Ex-date of the action (ISO-8601).
        value: Numeric value (dividend per share / split ratio / buyback price).
        description: Free-text description of the action.
    """

    ticker: str
    action_type: str
    ex_date: str
    value: float
    description: str = ""


# ============================================================================
# EarningsAlpha Schemas
# ============================================================================


@dataclass
class WhisperSegment:
    """A single timestamped segment from Whisper transcription.

    Attributes:
        start: Start timestamp in seconds.
        end: End timestamp in seconds.
        text: Transcribed text for this segment.
    """

    start: float
    end: float
    text: str


@dataclass
class WhisperTranscript:
    """Complete Whisper transcription output.

    Attributes:
        text: Full concatenated transcript.
        segments: List of timestamped segments.
        language: Detected language code (e.g. ``"en"``).
        duration_seconds: Total audio duration.
    """

    text: str
    segments: list[WhisperSegment] = field(default_factory=list)
    language: str = "en"
    duration_seconds: float = 0.0


@dataclass
class AcousticFeatures:
    """Engineered acoustic features from an earnings call.

    Attributes:
        pause_rate: Pauses (>0.5s) per minute of speech.
        speech_rate_variance: Std-dev of words-per-minute across 30s windows.
        filler_density: Filler words per 100 words.
        pitch_variance: Spectral centroid variance (voice stress proxy).
        qa_hesitation_delta: Pause-rate difference between scripted section and Q&A.
        answer_latency: Average seconds before analyst answer begins after question.
    """

    pause_rate: float = 0.0
    speech_rate_variance: float = 0.0
    filler_density: float = 0.0
    pitch_variance: float = 0.0
    qa_hesitation_delta: float = 0.0
    answer_latency: float = 0.0


@dataclass
class SlideClassification:
    """Classification result for a single earnings call slide.

    Attributes:
        slide_index: Zero-based index of the slide in the deck.
        slide_type: Classified type of the slide.
        guidance_present: Whether explicit forward guidance is detected.
        confidence: Classifier confidence in ``[0, 1]``.
    """

    slide_index: int
    slide_type: SlideType
    guidance_present: bool = False
    confidence: float = 0.0


@dataclass
class SlideFeatures:
    """Aggregated features from all slides in an earnings deck.

    Attributes:
        forward_ratio: Fraction of slides classified as forward-looking.
        guidance_present: Whether any slide contains explicit guidance.
        visual_complexity: Average chart complexity score (0-1).
        hidden_metrics: Count of slides with financial data but no explicit labels.
        total_slides: Total number of slides analysed.
        classifications: Per-slide classification details.
    """

    forward_ratio: float = 0.0
    guidance_present: bool = False
    visual_complexity: float = 0.0
    hidden_metrics: int = 0
    total_slides: int = 0
    classifications: list[SlideClassification] = field(default_factory=list)


@dataclass
class TextFeatures:
    """NLP-derived features from the earnings call transcript.

    Attributes:
        hedging_density: Hedging phrases per 100 words.
        guidance_confidence: FinBERT sentiment score on guidance sentences.
        script_qa_consistency: Cosine similarity between scripted and Q&A sections.
        negative_language_acceleration: Hedging density change (last 30% vs first 30%).
    """

    hedging_density: float = 0.0
    guidance_confidence: float = 0.0
    script_qa_consistency: float = 0.0
    negative_language_acceleration: float = 0.0


@dataclass
class FeatureContribution:
    """SHAP-style feature importance for a single prediction.

    Attributes:
        feature_name: Name of the input feature.
        shap_value: SHAP contribution value.
        feature_value: Raw feature value used in this prediction.
    """

    feature_name: str
    shap_value: float
    feature_value: float


@dataclass
class EarningsSignal:
    """Fused multimodal signal from the EarningsAlpha engine.

    Attributes:
        ticker: Exchange ticker symbol.
        quarter: Quarter label (e.g. ``"Q3FY2024"``).
        revision_probability: Model-predicted probability of guidance revision.
        signal_strength: Qualitative signal label.
        feature_contributions: Per-feature SHAP explanations.
        acoustic_features: Raw acoustic feature values.
        slide_features: Raw slide feature values.
        text_features: Raw text feature values.
        model_version: Checkpoint version used for prediction.
        generated_at: ISO-8601 timestamp of generation.
    """

    ticker: str = ""
    quarter: str = ""
    revision_probability: float = 0.0
    signal_strength: SignalStrength = SignalStrength.NEUTRAL
    feature_contributions: list[FeatureContribution] = field(default_factory=list)
    acoustic_features: AcousticFeatures | None = None
    slide_features: SlideFeatures | None = None
    text_features: TextFeatures | None = None
    model_version: str = "v0.0.0"
    generated_at: str = ""


# ============================================================================
# SynergyCrew M&A Schemas
# ============================================================================


@dataclass
class ValuationRange:
    """Implied valuation from a specific methodology.

    Attributes:
        method: Valuation methodology name.
        low: Bear-case valuation.
        base: Base-case valuation.
        high: Bull-case valuation.
        currency: Currency code.
        key_assumptions: List of key modelling assumptions.
    """

    method: str
    low: float
    base: float
    high: float
    currency: str = "INR"
    key_assumptions: list[str] = field(default_factory=list)


@dataclass
class SynergyBreakdown:
    """Year-by-year synergy projection.

    Attributes:
        year: Projection year (1-indexed).
        revenue_synergies: Projected revenue synergies (INR Cr).
        cost_synergies: Projected cost synergies (INR Cr).
        total: Sum of revenue + cost synergies.
        realization_pct: Percentage of full synergies realised.
    """

    year: int
    revenue_synergies: float
    cost_synergies: float
    total: float
    realization_pct: float


@dataclass
class RegulatoryAssessment:
    """Regulatory risk assessment for an M&A transaction.

    Attributes:
        cci_filing_required: Whether CCI filing is mandatory.
        sector_approvals_needed: List of sector-specific approvals.
        estimated_approval_timeline: Estimated months to full approval.
        risk_level: Overall regulatory risk classification.
        notes: Free-text regulatory notes.
    """

    cci_filing_required: bool = False
    sector_approvals_needed: list[str] = field(default_factory=list)
    estimated_approval_timeline: int = 0
    risk_level: RiskLevel = RiskLevel.LOW
    notes: str = ""


@dataclass
class DealStructure:
    """Recommended M&A deal structure.

    Attributes:
        recommended_price: Recommended offer price per share.
        premium_to_market: Premium over current market price (%).
        payment_mix: Cash / stock mix description.
        financing_structure: How the deal is financed.
        key_conditions: List of key conditions precedent.
        recommendation: Overall recommendation text.
    """

    recommended_price: float = 0.0
    premium_to_market: float = 0.0
    payment_mix: str = ""
    financing_structure: str = ""
    key_conditions: list[str] = field(default_factory=list)
    recommendation: str = ""


@dataclass
class AgentOutput:
    """Structured output from a single CrewAI agent.

    Attributes:
        agent_role: Role of the agent that produced this output.
        task_description: Brief description of the agent's task.
        output: Full text output from the agent.
        execution_time_seconds: Wall-clock time taken by the agent.
    """

    agent_role: str
    task_description: str
    output: str
    execution_time_seconds: float = 0.0


@dataclass
class MAReport:
    """Complete M&A evaluation report from SynergyCrew.

    Attributes:
        acquirer_ticker: Acquirer company ticker.
        target_ticker: Target company ticker.
        acquirer_name: Acquirer company name.
        target_name: Target company name.
        executive_summary: High-level deal summary.
        target_analysis: Detailed target fundamental analysis.
        valuations: List of valuation ranges by method.
        synergies: Year-by-year synergy projections.
        synergy_npv: NPV of total synergies.
        regulatory: Regulatory risk assessment.
        deal_structure: Recommended deal structure.
        agent_outputs: Per-agent raw outputs.
        overall_recommendation: Go / No-Go / Conditional recommendation.
        generated_at: ISO-8601 timestamp.
        execution_time_seconds: Total crew execution time.
    """

    acquirer_ticker: str = ""
    target_ticker: str = ""
    acquirer_name: str = ""
    target_name: str = ""
    executive_summary: str = ""
    target_analysis: str = ""
    valuations: list[ValuationRange] = field(default_factory=list)
    synergies: list[SynergyBreakdown] = field(default_factory=list)
    synergy_npv: float = 0.0
    regulatory: RegulatoryAssessment = field(default_factory=RegulatoryAssessment)
    deal_structure: DealStructure = field(default_factory=DealStructure)
    agent_outputs: list[AgentOutput] = field(default_factory=list)
    overall_recommendation: str = ""
    generated_at: str = ""
    execution_time_seconds: float = 0.0


# ============================================================================
# Backtesting Schemas
# ============================================================================


@dataclass
class BacktestResult:
    """Results from the EarningsAlpha backtesting engine.

    Attributes:
        strategy_name: Name of the strategy tested.
        total_return: Cumulative return (%).
        benchmark_return: Buy-and-hold benchmark return (%).
        sharpe_ratio: Annualised Sharpe ratio.
        max_drawdown: Maximum drawdown (%).
        win_rate: Fraction of profitable trades.
        total_trades: Total number of trades executed.
        avg_holding_period_days: Average holding period in days.
        multimodal_metrics: Full metrics for multimodal strategy.
        text_only_metrics: Baseline metrics using only text features.
        comparison_table: Side-by-side comparison dict.
        generated_at: ISO-8601 timestamp.
    """

    strategy_name: str = ""
    total_return: float = 0.0
    benchmark_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    avg_holding_period_days: float = 0.0
    multimodal_metrics: dict[str, float] = field(default_factory=dict)
    text_only_metrics: dict[str, float] = field(default_factory=dict)
    comparison_table: dict[str, Any] = field(default_factory=dict)
    generated_at: str = ""


# ============================================================================
# API Request / Response Models (Pydantic)
# ============================================================================


class RAGQueryRequest(BaseModel):
    """Request body for ``POST /api/v1/rag/query``.

    Attributes:
        query: Natural-language financial query.
        include_sources: Whether to include source citations.
        top_k: Number of retrieval results.
    """

    query: str = Field(..., min_length=1, max_length=2000, description="Financial query")
    include_sources: bool = Field(default=True, description="Include source citations")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to retrieve")


class RAGQueryResponse(BaseModel):
    """Response body for ``POST /api/v1/rag/query``.

    Attributes:
        answer: Synthesised answer to the query.
        sources: List of source citations with dates and documents.
        routing_used: Which retrieval path was selected.
        latency_ms: End-to-end latency in milliseconds.
    """

    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    routing_used: str = ""
    latency_ms: float = 0.0


class FinSageRequest(BaseModel):
    """Request body for ``POST /api/v1/finsage/analyze``.

    Attributes:
        query: Analysis query.
        context: Optional additional context.
        mode: Analysis mode — ``"analysis"``, ``"summary"``, ``"comparison"``.
    """

    query: str = Field(..., min_length=1, max_length=2000)
    context: str = Field(default="", max_length=5000)
    mode: str = Field(default="analysis", pattern="^(analysis|summary|comparison)$")


class FinSageResponse(BaseModel):
    """Response body for ``POST /api/v1/finsage/analyze``.

    Attributes:
        analysis: Generated financial analysis text.
        data_sources: Sources used during analysis.
        model_used: Model identifier (fine-tuned or fallback).
        tokens_used: Approximate token count.
    """

    analysis: str
    data_sources: list[str] = Field(default_factory=list)
    model_used: str = ""
    tokens_used: int = 0


class CrewEvaluationRequest(BaseModel):
    """Request body for ``POST /api/v1/crew/evaluate-target``.

    Attributes:
        acquirer_ticker: NSE ticker of the acquiring company.
        target_ticker: NSE ticker of the target company.
    """

    acquirer_ticker: str = Field(..., min_length=1, max_length=30)
    target_ticker: str = Field(..., min_length=1, max_length=30)


class CrewEvaluationResponse(BaseModel):
    """Response body for ``POST /api/v1/crew/evaluate-target``.

    Attributes:
        status: Task status — ``"accepted"``, ``"running"``, ``"completed"``.
        task_id: Unique identifier for the background task.
        message: Human-readable status message.
        report: Completed MA report (populated when status is ``"completed"``).
        pdf_download_url: URL to download the generated PDF memo.
    """

    status: str
    task_id: str = ""
    message: str = ""
    report: dict[str, Any] | None = None
    pdf_download_url: str | None = None


class EarningsAnalysisResponse(BaseModel):
    """Response body for ``POST /api/v1/earnings/analyze``.

    Attributes:
        signal: Overall signal classification.
        revision_probability: Predicted probability of guidance revision.
        acoustic_features: Extracted acoustic features (if audio provided).
        slide_features: Extracted slide features.
        text_features: Extracted text features.
        shap_explanation: Per-feature SHAP values.
        model_version: Fusion model checkpoint version.
    """

    signal: str
    revision_probability: float
    acoustic_features: dict[str, float] | None = None
    slide_features: dict[str, Any] | None = None
    text_features: dict[str, float] | None = None
    shap_explanation: list[dict[str, float]] = Field(default_factory=list)
    model_version: str = ""


class HealthResponse(BaseModel):
    """Response body for ``GET /api/v1/health``.

    Attributes:
        status: Overall health status.
        version: Application version string.
        environment: Current runtime environment.
        services: Per-service health status dict.
        uptime_seconds: Server uptime in seconds.
    """

    status: str
    version: str = "1.0.0"
    environment: str = "development"
    services: dict[str, str] = Field(default_factory=dict)
    uptime_seconds: float = 0.0


class IngestRequest(BaseModel):
    """Request body for ``POST /api/v1/data/ingest``.

    Attributes:
        ticker: Company ticker symbol to ingest data for.
        fiscal_year: Target fiscal year (e.g. ``"FY2024"``).
        document_type: Type of document to ingest.
    """

    ticker: str = Field(..., min_length=1, max_length=30)
    fiscal_year: str = Field(..., pattern=r"^FY\d{4}$")
    document_type: str = Field(
        default="annual_report", pattern="^(annual_report|quarterly|earnings_call)$"
    )
