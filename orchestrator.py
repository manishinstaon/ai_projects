"""
Orchestrator — wires the five agents together following the execution
sequence mandated by the spec:

    market_data = market_data_agent(symbol)                     # sequential, first
    fundamental_result, news_result = run_parallel(              # concurrent
        company_researcher(symbol), news_researcher(symbol)
    )
    analysis = data_analyst(market_data, fundamental_result, news_result)
    recommendation = financial_expert(market_data, fundamental_result,
                                       news_result, analysis)

The architecture is intentionally modular: additional agents (Technical
Analyst, Macro Economic, Sector Analyst, Risk Management, Portfolio
Manager, Earnings Forecast, SEC/Regulatory Filing, ...) can be added as
new async functions in agents.py and slotted into `run_pipeline` (either
into the parallel research fan-out, or as an extra stage before the
Financial Expert) without restructuring the rest of the system.
"""
from __future__ import annotations

import asyncio
import logging

import agents
from config import SETTINGS
from market_data import ExchangeAmbiguousError, get_market_data
from schemas import PipelineResult

logging.basicConfig(
    level=SETTINGS.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("financial_expert.orchestrator")


async def run_pipeline(symbol: str, exchange_hint: str | None = None) -> PipelineResult:
    symbol = symbol.strip().upper()
    logger.info("Pipeline start for symbol=%s exchange_hint=%s", symbol, exchange_hint)

    # --- Agent 1: Market Data (sequential, must complete first — the
    # researchers need the resolved ticker/company name as context) ---
    try:
        market_data = get_market_data(symbol, exchange_hint)
    except ExchangeAmbiguousError as exc:
        # Surface this to the caller so the CLI/UI can prompt the user,
        # per rule: "If the exchange is ambiguous, ask for the exchange
        # before proceeding."
        raise

    logger.info(
        "Market data resolved: ticker=%s company=%s realtime=%s",
        market_data.resolved_ticker, market_data.company_name, market_data.is_realtime,
    )

    # --- Agents 2 & 3: Company Researcher + News Researcher, IN PARALLEL ---
    # Neither waits on the other, per system rules 3-4.
    logger.info("Launching Company Researcher and News Researcher in parallel")
    fundamental_result, news_result = await asyncio.wait_for(
        asyncio.gather(
            agents.company_researcher(symbol, market_data),
            agents.news_researcher(symbol, market_data),
        ),
        timeout=SETTINGS.agent_timeout_seconds * 2,  # two concurrent web-search agents
    )

    if not fundamental_result.ok:
        logger.warning("Company Researcher failed: %s", fundamental_result.error)
    if not news_result.ok:
        logger.warning("News Researcher failed: %s", news_result.error)

    # --- Agent 4: Data Analyst (needs BOTH prior outputs) ---
    logger.info("Running Data Analyst")
    analysis = await asyncio.wait_for(
        agents.data_analyst(symbol, market_data, fundamental_result, news_result),
        timeout=SETTINGS.agent_timeout_seconds,
    )
    if not analysis.ok:
        logger.warning("Data Analyst failed: %s", analysis.error)

    # --- Agent 5: Financial Expert (needs the Data Analyst's full output) ---
    logger.info("Running Financial Expert")
    recommendation = await asyncio.wait_for(
        agents.financial_expert(symbol, market_data, fundamental_result, news_result, analysis),
        timeout=SETTINGS.agent_timeout_seconds,
    )
    if not recommendation.ok:
        logger.error("Financial Expert failed: %s", recommendation.error)

    final_report = recommendation.content if recommendation.ok else _fallback_report(
        symbol, market_data, fundamental_result, news_result, analysis, recommendation
    )

    logger.info("Pipeline complete for symbol=%s", symbol)
    return PipelineResult(
        symbol=symbol,
        market_data=market_data,
        fundamental_research=fundamental_result,
        news_research=news_result,
        data_analyst=analysis,
        financial_expert=recommendation,
        final_report=final_report,
    )


def _fallback_report(symbol, market_data, fundamental_result, news_result, analysis, recommendation) -> str:
    """If the Financial Expert agent itself fails after retries, still
    return something useful and honest rather than crashing the caller."""
    return (
        "==================================================\n"
        "FINANCIAL EXPERT STOCK REPORT (DEGRADED — AGENT FAILURE)\n"
        "==================================================\n\n"
        f"Stock: {symbol}\n"
        f"Company: {market_data.company_name}\n"
        f"Exchange: {market_data.exchange}\n\n"
        f"Latest Price: {market_data.current_price} {market_data.currency}\n"
        f"Price Timestamp: {market_data.timestamp}\n\n"
        "The Financial Expert agent could not produce a final recommendation "
        f"after {SETTINGS.max_retries} attempts. Error: {recommendation.error}\n\n"
        "Partial evidence collected before the failure:\n\n"
        f"--- Fundamental Research ---\n{fundamental_result.content or 'Data unavailable.'}\n\n"
        f"--- News Research ---\n{news_result.content or 'Data unavailable.'}\n\n"
        f"--- Data Analyst ---\n{analysis.content or 'Data unavailable.'}\n\n"
        "No BUY/HOLD/SELL position is issued in this degraded state.\n"
    )


def run_pipeline_sync(symbol: str, exchange_hint: str | None = None) -> PipelineResult:
    """Convenience sync wrapper for non-async callers (e.g. a simple CLI)."""
    return asyncio.run(run_pipeline(symbol, exchange_hint))
