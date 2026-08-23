"""
Structured data objects passed between agents.

Using explicit dataclasses (rather than free-form strings) keeps the
agent-to-agent handoff auditable: every field is either a verified fact,
an explicitly-labelled "Data unavailable", or text produced by an LLM
agent whose prompt is defined in agents.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

DATA_UNAVAILABLE = "Data unavailable."


@dataclass
class MarketData:
    symbol: str
    resolved_ticker: str
    company_name: str
    exchange: str
    currency: str
    current_price: Optional[float]
    previous_close: Optional[float]
    day_high: Optional[float]
    day_low: Optional[float]
    week52_high: Optional[float]
    week52_low: Optional[float]
    market_cap: Optional[float]
    volume: Optional[int]
    avg_volume: Optional[int]
    timestamp: str
    is_realtime: bool
    source: str = "Yahoo Finance (yfinance)"

    def price_line(self) -> str:
        if not self.is_realtime:
            return (
                f"Real-time price unavailable. Showing the latest available "
                f"market price as of {self.timestamp}."
            )
        return f"Latest price as of {self.timestamp}."


@dataclass
class AgentResult:
    """Generic wrapper for an LLM agent's output plus provenance metadata."""

    agent_name: str
    content: str
    model: str
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    citations: list = field(default_factory=list)  # list of {url, title} dicts
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class PipelineResult:
    symbol: str
    market_data: MarketData
    fundamental_research: AgentResult
    news_research: AgentResult
    data_analyst: AgentResult
    financial_expert: AgentResult
    final_report: str
