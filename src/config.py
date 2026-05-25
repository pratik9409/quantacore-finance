"""QuantaCore Financial Intelligence Platform — Central Configuration.

This is the single source of truth for all application settings.
Every other module imports ``get_settings()`` from here.

Settings are loaded from environment variables (with ``.env`` fallback)
via *pydantic-settings*.  Never hard-code secrets or paths.
"""

from __future__ import annotations

__all__ = [
    "Settings",
    "get_settings",
    "NIFTY50_TICKERS",
]

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment / ``.env`` file.

    Attributes:
        app_env: Runtime environment — ``development`` or ``production``.
        app_host: Bind host for uvicorn.
        app_port: Bind port for uvicorn.
        log_level: Loguru / stdlib log level string.
        openai_api_key: OpenAI API key.
        openai_model: Default OpenAI model for heavy lifting.
        openai_mini_model: Lightweight model for classification / routing.
        hf_token: HuggingFace Hub access token.
        hf_finsage_model: Base model ID on HuggingFace for FinSage DPO.
        neo4j_uri: Neo4j connection URI (bolt or neo4j+s).
        neo4j_username: Neo4j authentication username.
        neo4j_password: Neo4j authentication password.
        wandb_api_key: Weights & Biases API key.
        wandb_project: W&B project name.
        wandb_entity: W&B entity (user or team).
        faiss_index_path: Filesystem path for persisted FAISS index.
        checkpoints_dir: Root directory for model checkpoints.
        reports_dir: Directory for generated PDF reports.
        data_raw_dir: Directory for raw downloaded data.
        enable_finsage: Feature flag — enable FinSage DPO subsystem.
        enable_earnings_alpha: Feature flag — enable EarningsAlpha engine.
        enable_crew_ma: Feature flag — enable SynergyCrew M&A system.
        enable_temporal_rag: Feature flag — enable TemporalFinRAG.
        rag_top_k: Default number of results to retrieve in RAG queries.
        finsage_max_tokens: Maximum generation length for FinSage.
        confidence_threshold: Minimum probability to trigger an EarningsAlpha signal.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────
    app_env: Literal["development", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # ── OpenAI ───────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"
    openai_mini_model: str = "gpt-4o-mini"

    # ── HuggingFace ──────────────────────────────────────────────────────
    hf_token: str = Field(default="", alias="HF_TOKEN")
    hf_finsage_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # ── Neo4j ────────────────────────────────────────────────────────────
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_username: str = Field(default="neo4j", alias="NEO4J_USERNAME")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")

    # ── Weights & Biases ─────────────────────────────────────────────────
    wandb_api_key: str = Field(default="", alias="WANDB_API_KEY")
    wandb_project: str = "quantacore-finance"
    wandb_entity: str = ""

    # ── Paths ────────────────────────────────────────────────────────────
    faiss_index_path: Path = Path("./data/faiss_index")
    checkpoints_dir: Path = Path("./checkpoints")
    reports_dir: Path = Path("./reports")
    data_raw_dir: Path = Path("./data/raw")

    # ── Feature Flags ────────────────────────────────────────────────────
    enable_finsage: bool = True
    enable_earnings_alpha: bool = True
    enable_crew_ma: bool = True
    enable_temporal_rag: bool = True

    # ── Model Settings ───────────────────────────────────────────────────
    rag_top_k: int = 5
    finsage_max_tokens: int = 1024
    confidence_threshold: float = 0.70

    @property
    def is_production(self) -> bool:
        """Return ``True`` when running in production mode."""
        return self.app_env == "production"


# ── NIFTY-50 Universe ────────────────────────────────────────────────────
NIFTY50_TICKERS: list[str] = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "BAJFINANCE.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "HCLTECH.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "MARUTI.NS",
    "TITAN.NS",
    "SBIN.NS",
    "WIPRO.NS",
    "SUNPHARMA.NS",
    "ONGC.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "ULTRACEMCO.NS",
    "BAJAJFINSV.NS",
    "ITC.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "M&M.NS",
    "BAJAJ-AUTO.NS",
    "HEROMOTOCO.NS",
    "DIVISLAB.NS",
    "CIPLA.NS",
    "DRREDDY.NS",
    "TECHM.NS",
    "ADANIPORTS.NS",
    "COALINDIA.NS",
    "BPCL.NS",
    "EICHERMOT.NS",
    "NESTLEIND.NS",
    "BRITANNIA.NS",
    "GRASIM.NS",
    "SHREECEM.NS",
    "TATACONSUM.NS",
    "APOLLOHOSP.NS",
    "TATAMOTORS.NS",
    "INDUSINDBK.NS",
    "HDFCLIFE.NS",
    "SBILIFE.NS",
    "UPL.NS",
    "HINDALCO.NS",
    "ADANIENT.NS",
    "LTIM.NS",
]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    Returns:
        Settings: The validated application settings instance.
    """
    return Settings()
