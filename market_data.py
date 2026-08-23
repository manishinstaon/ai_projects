"""
AGENT 1 — MARKET DATA AGENT

Retrieves the latest available market data for a symbol using yfinance
(Yahoo Finance). This agent never fabricates a price: if a field can't be
retrieved it is left as None and the report layer renders "Data unavailable."

Exchange resolution:
    Many symbols (e.g. "RELIANCE", "TCS", "INFY") are ambiguous without an
    exchange suffix. This module tries the caller-specified exchange first;
    if none is specified it tries a small set of common suffixes and raises
    ExchangeAmbiguousError if more than one resolves to a *different* live
    company, per system rule: "If the exchange is ambiguous, ask for the
    exchange before proceeding."
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

from config import SETTINGS
from schemas import MarketData

logger = logging.getLogger("financial_expert.market_data")

EXCHANGE_SUFFIX_LABELS = {
    "": "US (NASDAQ/NYSE) or unsuffixed listing",
    ".NS": "NSE (India)",
    ".BO": "BSE (India)",
    ".L": "LSE (UK)",
    ".TO": "TSX (Canada)",
    ".HK": "HKEX (Hong Kong)",
}


class ExchangeAmbiguousError(Exception):
    """Raised when a symbol resolves on more than one exchange and the
    caller did not disambiguate. Carries the candidate list."""

    def __init__(self, symbol: str, candidates: list[str]):
        self.symbol = symbol
        self.candidates = candidates
        labels = ", ".join(f"{c} ({EXCHANGE_SUFFIX_LABELS.get(c[len(symbol):], c)})" for c in candidates)
        super().__init__(
            f"Symbol '{symbol}' is ambiguous across exchanges: {labels}. "
            f"Please re-run with an explicit exchange suffix, e.g. "
            f"'{candidates[0]}'."
        )


@retry(
    stop=stop_after_attempt(SETTINGS.max_retries),
    wait=wait_exponential(multiplier=1, min=SETTINGS.retry_min_wait_seconds, max=SETTINGS.retry_max_wait_seconds),
    reraise=True,
)
def _fetch_ticker_info(ticker: str) -> Optional[dict]:
    """Fetch fast_info + info for a single ticker. Returns None if the
    ticker doesn't resolve to a tradable instrument."""
    t = yf.Ticker(ticker)
    try:
        fast = t.fast_info
        # A ticker that doesn't exist typically has no last_price.
        if fast is None or getattr(fast, "last_price", None) is None:
            return None
    except Exception as exc:  # noqa: BLE001
        logger.debug("fast_info failed for %s: %s", ticker, exc)
        return None

    info = {}
    try:
        info = t.info or {}
    except Exception as exc:  # noqa: BLE001
        logger.debug("info failed for %s: %s", ticker, exc)

    return {"fast_info": fast, "info": info}


def resolve_symbol(symbol: str, exchange_hint: Optional[str] = None) -> str:
    """
    Resolve a bare symbol (e.g. "RELIANCE") to a yfinance ticker
    (e.g. "RELIANCE.NS"), raising ExchangeAmbiguousError if more than one
    exchange candidate resolves and the caller hasn't disambiguated.
    """
    symbol = symbol.strip().upper()

    if exchange_hint:
        hint = exchange_hint.strip()
        if not hint.startswith("."):
            hint = "." + hint if hint else ""
        return f"{symbol}{hint}" if hint else symbol

    # Symbol already carries a suffix (e.g. user passed "TCS.NS" directly).
    if "." in symbol:
        return symbol

    candidates = []
    for suffix in SETTINGS.default_exchange_suffixes:
        ticker = f"{symbol}{suffix}"
        data = _fetch_ticker_info(ticker)
        if data is not None:
            candidates.append(ticker)

    if len(candidates) == 0:
        # Nothing resolved; return the bare symbol and let the caller's
        # downstream fetch surface "Data unavailable."
        return symbol
    if len(candidates) == 1:
        return candidates[0]

    raise ExchangeAmbiguousError(symbol, candidates)


def get_market_data(symbol: str, exchange_hint: Optional[str] = None) -> MarketData:
    """Top-level entry point for Agent 1."""
    resolved = resolve_symbol(symbol, exchange_hint)
    data = _fetch_ticker_info(resolved)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if data is None:
        logger.warning("No market data resolved for symbol=%s resolved=%s", symbol, resolved)
        return MarketData(
            symbol=symbol,
            resolved_ticker=resolved,
            company_name="Data unavailable.",
            exchange="Data unavailable.",
            currency="Data unavailable.",
            current_price=None,
            previous_close=None,
            day_high=None,
            day_low=None,
            week52_high=None,
            week52_low=None,
            market_cap=None,
            volume=None,
            avg_volume=None,
            timestamp=now,
            is_realtime=False,
        )

    fast = data["fast_info"]
    info = data["info"]

    def _get(obj, *keys):
        for k in keys:
            try:
                v = obj[k] if isinstance(obj, dict) else getattr(obj, k)
            except (KeyError, AttributeError, TypeError):
                v = None
            if v is not None:
                return v
        return None

    current_price = _get(fast, "last_price")
    previous_close = _get(fast, "previous_close") or info.get("previousClose")
    day_high = _get(fast, "day_high") or info.get("dayHigh")
    day_low = _get(fast, "day_low") or info.get("dayLow")
    week52_high = _get(fast, "year_high") or info.get("fiftyTwoWeekHigh")
    week52_low = _get(fast, "year_low") or info.get("fiftyTwoWeekLow")
    market_cap = _get(fast, "market_cap") or info.get("marketCap")
    volume = _get(fast, "last_volume") or info.get("volume")
    avg_volume = info.get("averageVolume") or info.get("averageDailyVolume10Day")
    currency = _get(fast, "currency") or info.get("currency") or "Data unavailable."
    company_name = info.get("longName") or info.get("shortName") or symbol
    exchange = info.get("exchange") or info.get("fullExchangeName") or "Data unavailable."

    # yfinance doesn't give an explicit "is this real-time" flag; we treat
    # a successfully-resolved fast_info price as the latest available quote
    # (which for many markets is delayed 15 min, not literally real-time).
    return MarketData(
        symbol=symbol,
        resolved_ticker=resolved,
        company_name=company_name,
        exchange=exchange,
        currency=currency,
        current_price=current_price,
        previous_close=previous_close,
        day_high=day_high,
        day_low=day_low,
        week52_high=week52_high,
        week52_low=week52_low,
        market_cap=market_cap,
        volume=int(volume) if volume else None,
        avg_volume=int(avg_volume) if avg_volume else None,
        timestamp=now,
        is_realtime=current_price is not None,
    )
