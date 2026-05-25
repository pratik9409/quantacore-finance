# src/config.py — Complete Implementation

Copy this file exactly. Every other module imports `get_settings()` from here.

```python
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the QuantaCore platform.

    All values are loaded from environment variables / .env file.
    Never instantiate directly — use get_settings() instead.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_env: Literal["development", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"
    openai_mini_model: str = "gpt-4o-mini"

    # HuggingFace
    hf_token: str = Field(default="", alias="HF_TOKEN")
    hf_finsage_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_username: str = Field(default="neo4j", alias="NEO4J_USERNAME")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")

    # W&B
    wandb_api_key: str = Field(default="", alias="WANDB_API_KEY")
    wandb_project: str = "quantacore-finance"
    wandb_entity: str = ""

    # Paths
    faiss_index_path: Path = Path("./data/faiss_index")
    checkpoints_dir: Path = Path("./checkpoints")
    reports_dir: Path = Path("./reports")
    data_raw_dir: Path = Path("./data/raw")

    # Feature flags
    enable_finsage: bool = True
    enable_earnings_alpha: bool = True
    enable_crew_ma: bool = True
    enable_temporal_rag: bool = True

    # Model settings
    rag_top_k: int = 5
    finsage_max_tokens: int = 1024
    confidence_threshold: float = 0.70

    @property
    def is_production(self) -> bool:
        """Return True if running in production environment."""
        return self.app_env == "production"


# Nifty50 ticker list for data ingestion — defined at module level as a constant
NIFTY50_TICKERS: list[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "HINDUNILVR.NS",
    "ICICIBANK.NS", "BAJFINANCE.NS", "KOTAKBANK.NS", "LT.NS", "HCLTECH.NS",
    "ASIANPAINT.NS", "AXISBANK.NS", "MARUTI.NS", "TITAN.NS", "SBIN.NS",
    "WIPRO.NS", "SUNPHARMA.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS",
    "ULTRACEMCO.NS", "BAJAJFINSV.NS", "ITC.NS", "TATASTEEL.NS", "JSWSTEEL.NS",
    "M&M.NS", "BAJAJ-AUTO.NS", "HEROMOTOCO.NS", "DIVISLAB.NS", "CIPLA.NS",
    "DRREDDY.NS", "TECHM.NS", "ADANIPORTS.NS", "COALINDIA.NS", "BPCL.NS",
    "EICHERMOT.NS", "NESTLEIND.NS", "BRITANNIA.NS", "GRASIM.NS", "SHREECEM.NS",
    "TATACONSUM.NS", "APOLLOHOSP.NS", "TATAMOTORS.NS", "INDUSINDBK.NS",
    "HDFCLIFE.NS", "SBILIFE.NS", "UPL.NS", "HINDALCO.NS", "ADANIENT.NS", "LTIM.NS",
]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (cached after first call)."""
    return Settings()
```
