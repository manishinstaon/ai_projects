"""
Central configuration for the AI Financial Expert Advisor system.

Everything an operator would want to tune lives here, and (almost) everything
can be overridden with an environment variable so the pipeline stays
configurable without code changes, per the project's system rules.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AgentModelConfig:
    """Model + sampling parameters. Different agents can use different models
    (e.g. a cheaper/faster model for the Market Data Agent, a stronger model
    for the Financial Expert Agent) without touching orchestration code."""

    model: str = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
    max_tokens: int = _env_int("OPENAI_MAX_TOKENS", 4000)
    temperature: float = _env_float("OPENAI_TEMPERATURE", 0.2)


@dataclass(frozen=True)
class Settings:
    # --- Model configs per agent (all default to the same model, but are
    # independently overridable) ---
    market_data_model: AgentModelConfig = field(default_factory=AgentModelConfig)
    company_research_model: AgentModelConfig = field(default_factory=AgentModelConfig)
    news_research_model: AgentModelConfig = field(default_factory=AgentModelConfig)
    data_analyst_model: AgentModelConfig = field(
        default_factory=lambda: AgentModelConfig(
            max_tokens=_env_int("DATA_ANALYST_MAX_TOKENS", 5000)
        )
    )
    financial_expert_model: AgentModelConfig = field(
        default_factory=lambda: AgentModelConfig(
            max_tokens=_env_int("FINANCIAL_EXPERT_MAX_TOKENS", 5000)
        )
    )

    # --- Reliability ---
    max_retries: int = _env_int("AGENT_MAX_RETRIES", 3)
    retry_min_wait_seconds: float = _env_float("AGENT_RETRY_MIN_WAIT", 2.0)
    retry_max_wait_seconds: float = _env_float("AGENT_RETRY_MAX_WAIT", 20.0)
    agent_timeout_seconds: float = _env_float("AGENT_TIMEOUT_SECONDS", 120.0)

    # --- Research depth ---
    web_search_max_uses_research: int = _env_int("WEB_SEARCH_MAX_USES_RESEARCH", 6)
    news_lookback_days: int = _env_int("NEWS_LOOKBACK_DAYS", 90)

    # --- Market data ---
    default_exchange_suffixes: tuple = (
        "",       # US / unsuffixed (NYSE, NASDAQ)
        ".NS",    # NSE (India)
        ".BO",    # BSE (India)
    )

    # --- Logging ---
    log_level: str = os.environ.get("LOG_LEVEL", "INFO")


SETTINGS = Settings()

DISCLAIMER = (
    "This analysis is generated from publicly available information and is for\n"
    "research and educational purposes only. It is not personalized financial\n"
    "advice. Investment decisions should consider the investor's objectives,\n"
    "risk tolerance, time horizon, and independent professional advice."
)
