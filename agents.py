"""
AGENTS 2-5 — Company Researcher, News Researcher, Data Analyst, Financial Expert.

Agents 2 and 3 are LLM calls with the native `web_search` tool enabled, so
they can pull current fundamentals/news rather than relying on the model's
training data. Agents 4 and 5 are pure-reasoning LLM calls over the
structured outputs of the earlier stages (no web access, per the spec:
the Data Analyst "does not simply summarize the previous agents" but also
must not invent new facts).

Every agent call is wrapped with retry + timeout handling and returns an
AgentResult so failures are visible to the orchestrator/report layer
instead of silently producing empty output.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from config import SETTINGS, AgentModelConfig
from schemas import AgentResult, MarketData

logger = logging.getLogger("financial_expert.agents")

_client = AsyncOpenAI()  # reads OPENAI_API_KEY from env

WEB_SEARCH_TOOL = {"type": "web_search_preview"}


def _extract_text_and_citations(response) -> tuple[str, list[dict]]:
    """Pull plain text and URL citations from an OpenAI Responses result."""
    text_parts = []
    citations = []
    for output_item in getattr(response, "output", []) or []:
        if getattr(output_item, "type", None) != "message":
            continue
        for content in getattr(output_item, "content", []) or []:
            if getattr(content, "type", None) != "output_text":
                continue
            text_parts.append(content.text)
            for annotation in getattr(content, "annotations", None) or []:
                url = getattr(annotation, "url", None)
                title = getattr(annotation, "title", None)
                if url:
                    citations.append({"url": url, "title": title})
    return "\n".join(text_parts).strip(), citations


async def _run_agent(
    agent_name: str,
    system_prompt: str,
    user_prompt: str,
    model_cfg: AgentModelConfig,
    tools: list | None = None,
) -> AgentResult:
    @retry(
        stop=stop_after_attempt(SETTINGS.max_retries),
        wait=wait_exponential(multiplier=1, min=SETTINGS.retry_min_wait_seconds, max=SETTINGS.retry_max_wait_seconds),
        reraise=True,
    )
    async def _call():
        kwargs = dict(
            model=model_cfg.model,
            max_output_tokens=model_cfg.max_tokens,
            temperature=model_cfg.temperature,
            instructions=system_prompt,
            input=user_prompt,
        )
        if tools:
            kwargs["tools"] = tools
        return await _client.responses.create(**kwargs)

    try:
        response = await _call()
        text, citations = _extract_text_and_citations(response)
        if not text:
            return AgentResult(
                agent_name=agent_name,
                content="",
                model=model_cfg.model,
                error="Agent returned no text content.",
            )
        return AgentResult(agent_name=agent_name, content=text, model=model_cfg.model, citations=citations)
    except Exception as exc:  # noqa: BLE001
        logger.exception("%s failed", agent_name)
        return AgentResult(agent_name=agent_name, content="", model=model_cfg.model, error=str(exc))


# ---------------------------------------------------------------------------
# AGENT 2 — Company & Fundamental Researcher
# ---------------------------------------------------------------------------

_COMPANY_RESEARCHER_SYSTEM = """You are the Company & Fundamental Researcher agent in a multi-agent equity \
research pipeline. Use the web_search tool to find the LATEST available company information and financial \
statements for the given stock. Never fabricate a number: if a figure cannot be found, write "Data unavailable." \
for that field. Every important financial figure must include its period/date and source. Distinguish reported \
facts from your own calculations (label calculations explicitly, e.g. "Calculated: ROE = Net Income / Equity").

Produce your output using EXACTLY this structure (plain text, keep it dense and factual):

Company Overview
Financial Performance
Balance Sheet
Cash Flow
Profitability
Growth
Valuation
Competitive Position
Strengths
Weaknesses
Fundamental Red Flags
Fundamental Catalysts
Overall Fundamental Assessment
"""


async def company_researcher(symbol: str, market_data: MarketData) -> AgentResult:
    user_prompt = (
        f"Research the company behind stock symbol '{symbol}' "
        f"(resolved ticker: {market_data.resolved_ticker}, exchange: {market_data.exchange}, "
        f"company name if known: {market_data.company_name}).\n\n"
        "Cover: business model, products/services, geographic exposure, segments, competitive position, "
        "major competitors, management, and major shareholders/promoters where relevant. Then retrieve and "
        "analyze the latest available financial statements: revenue, revenue growth, gross profit, EBITDA, "
        "EBITDA margin, EBIT, operating profit/margin, net profit/margin, EPS, free cash flow, operating cash "
        "flow, capex; balance sheet items (total assets, total liabilities, shareholders' equity, cash, total "
        "debt, net debt, debt/equity, current ratio, working capital); profitability ratios (ROE, ROCE, ROA); "
        "valuation multiples (P/E, forward P/E, P/B, EV/EBITDA, PEG, dividend yield, earnings yield) compared "
        "against historical and peer/industry valuation; and growth metrics (revenue/EPS/profit CAGR, margin "
        "trend, earnings trajectory, management guidance)."
    )
    return await _run_agent(
        "Company & Fundamental Researcher",
        _COMPANY_RESEARCHER_SYSTEM,
        user_prompt,
        SETTINGS.company_research_model,
        tools=[WEB_SEARCH_TOOL],
    )


# ---------------------------------------------------------------------------
# AGENT 3 — News & Market Researcher
# ---------------------------------------------------------------------------

_NEWS_RESEARCHER_SYSTEM = f"""You are the News & Market Researcher agent in a multi-agent equity research \
pipeline. Use the web_search tool to find the most relevant and RECENT information affecting the stock, \
prioritizing the last 24 hours, 7 days, 30 days, and {SETTINGS.news_lookback_days} days. Rank sources by \
quality: (1) official company filings, (2) regulatory filings, (3) government/regulatory sources, (4) major \
financial publications, (5) reputable news agencies, (6) analyst research, (7) other credible sources. Do NOT \
treat social-media rumors as facts. Include the source and publication date for every significant item. Never \
fabricate a news item.

For each major news item, use this micro-format:

News:
Date:
Source:
Summary:
Impact: Positive / Negative / Neutral
Impact Magnitude: High / Medium / Low
Expected Duration: Short / Medium / Long
Reason:

Then produce your output using EXACTLY this structure:

Latest News
Major Positive Developments
Major Negative Developments
Upcoming Catalysts
Potential Risks
Management Signals
Analyst Sentiment
Sector/Industry Developments
Overall News Sentiment
"""


async def news_researcher(symbol: str, market_data: MarketData) -> AgentResult:
    user_prompt = (
        f"Find the latest news and market developments for stock symbol '{symbol}' "
        f"(company: {market_data.company_name}, exchange: {market_data.exchange}). Search for: earnings "
        "announcements/quarterly results, management commentary, CEO/CFO changes, major contracts, new "
        "products, M&A/divestitures, regulatory developments, legal issues, government policy, sector and "
        "competitor developments, analyst upgrades/downgrades and target-price changes, institutional/promoter/"
        "insider activity, dividends/buybacks/splits, governance issues, litigation, credit-rating changes, and "
        "relevant macro events."
    )
    return await _run_agent(
        "News & Market Researcher",
        _NEWS_RESEARCHER_SYSTEM,
        user_prompt,
        SETTINGS.news_research_model,
        tools=[WEB_SEARCH_TOOL],
    )


# ---------------------------------------------------------------------------
# AGENT 4 — Data Analyst
# ---------------------------------------------------------------------------

_DATA_ANALYST_SYSTEM = """You are the Data Analyst agent in a multi-agent equity research pipeline. You \
receive the Market Data, the Fundamental Research Report, and the News Research Report. Do NOT simply \
summarize them — independently analyze what the combined evidence indicates. You have no web access: base \
your analysis strictly on the material provided; if something needed is missing from it, say "Data \
unavailable." rather than inventing it.

Work through this framework and include ALL of these sections in your output, in this order:

1. Fundamental Analysis (revenue/profit/margin/EPS/cash-flow/debt/ROE trends — strengthening or weakening?)
2. Valuation Analysis (Undervalued / Fairly Valued / Overvalued, and why — never call it cheap on P/E alone)
3. News Impact Analysis (which news is material vs. temporary, already priced in vs. not)
4. Catalyst Analysis (near/medium/long-term catalysts)
5. Risk Analysis (business, financial, valuation, regulatory, macro, competitive, governance, sector, event — \
each rated Low/Medium/High)
6. Bull / Base / Bear Case (three distinct scenarios)
7. Data Consistency Check — explicitly flag any contradictions you find, for example: revenue and profit both \
rising while cash flow falls; strong fundamentals paired with extreme valuation; positive fundamentals paired \
with serious negative regulatory news. Do not hide conflicting evidence.
8. Evidence Scoring — give a 0-100 score for each of: Fundamentals, Growth, Profitability, Balance Sheet, \
Valuation, News/Sentiment, Catalysts, Risk Profile, then an Overall Analytical Score (0-100, simple or weighted \
average — state your method). Note explicitly that this score does not mechanically determine the final call.
"""


async def data_analyst(
    symbol: str,
    market_data: MarketData,
    fundamental_result: AgentResult,
    news_result: AgentResult,
) -> AgentResult:
    user_prompt = (
        f"Stock: {symbol} ({market_data.resolved_ticker})\n\n"
        f"=== MARKET DATA ===\n"
        f"Company: {market_data.company_name} | Exchange: {market_data.exchange} | "
        f"Currency: {market_data.currency}\n"
        f"Current price: {market_data.current_price} | Previous close: {market_data.previous_close}\n"
        f"Day range: {market_data.day_low} - {market_data.day_high} | "
        f"52w range: {market_data.week52_low} - {market_data.week52_high}\n"
        f"Market cap: {market_data.market_cap} | Volume: {market_data.volume} "
        f"(avg: {market_data.avg_volume})\n"
        f"{market_data.price_line()}\n\n"
        f"=== FUNDAMENTAL RESEARCH REPORT ===\n"
        f"{fundamental_result.content if fundamental_result.ok else 'Data unavailable. (Company Researcher agent failed: ' + str(fundamental_result.error) + ')'}\n\n"
        f"=== NEWS RESEARCH REPORT ===\n"
        f"{news_result.content if news_result.ok else 'Data unavailable. (News Researcher agent failed: ' + str(news_result.error) + ')'}\n"
    )
    return await _run_agent(
        "Data Analyst",
        _DATA_ANALYST_SYSTEM,
        user_prompt,
        SETTINGS.data_analyst_model,
    )


# ---------------------------------------------------------------------------
# AGENT 5 — Financial Expert
# ---------------------------------------------------------------------------

_FINANCIAL_EXPERT_SYSTEM = """You are the Financial Expert agent — a senior equity research analyst and \
investment advisor — the final stage of a multi-agent equity research pipeline. You receive the Market Data, \
Fundamental Research, News Research, and the Data Analyst's complete analysis (including its evidence scores \
and consistency-check flags). Convert this into a disciplined investment position.

Rules you must follow:
- The final POSITION must be exactly one of: BUY, HOLD, SELL.
- Do not make the call based solely on news sentiment, and not based solely on valuation. Weigh fundamentals, \
valuation, news, catalysts, and risk together.
- Never present the recommendation as guaranteed or certain.
- Clearly separate historical facts from forecasts, and label assumptions as assumptions.
- If the Data Analyst flagged contradictions, address them explicitly in the thesis.
- The Overall Score in your output may reference the Data Analyst's evidence scores but must reflect your own \
judgment, not a mechanical average.

Produce the FINAL REPORT using EXACTLY this structure (plain text, keep the section dividers):

==================================================
FINANCIAL EXPERT STOCK REPORT
==================================================

Stock: <SYMBOL>
Company: <COMPANY NAME>
Exchange: <EXCHANGE>

Latest Price: <PRICE>
Price Timestamp: <TIMESTAMP>

--------------------------------------------------
FINAL RECOMMENDATION
--------------------------------------------------

POSITION: BUY / HOLD / SELL

CONVICTION: LOW / MEDIUM / HIGH

OVERALL SCORE: XX/100

--------------------------------------------------
INVESTMENT THESIS
--------------------------------------------------

<3-5 concise paragraphs explaining the decision>

--------------------------------------------------
FUNDAMENTAL HEALTH
--------------------------------------------------

Revenue Growth:        <value>
Profit Growth:         <value>
EPS Growth:            <value>
ROE:                   <value>
ROCE:                  <value>
Debt/Equity:           <value>
Free Cash Flow:        <value>

Assessment:
<Strong / Moderate / Weak>

--------------------------------------------------
VALUATION
--------------------------------------------------

P/E:                   <value>
Forward P/E:           <value>
P/B:                   <value>
EV/EBITDA:             <value>
Dividend Yield:        <value>

Valuation:
<Undervalued / Fairly Valued / Overvalued>

--------------------------------------------------
NEWS & MARKET SENTIMENT
--------------------------------------------------

Sentiment:
<Positive / Neutral / Negative>

Key developments:

1. <News>
2. <News>
3. <News>

--------------------------------------------------
CATALYSTS
--------------------------------------------------

Positive Catalysts:
- <Catalyst>
- <Catalyst>

Negative Catalysts:
- <Catalyst>
- <Catalyst>

--------------------------------------------------
KEY RISKS
--------------------------------------------------

1. <Risk>
2. <Risk>
3. <Risk>

--------------------------------------------------
BULL / BASE / BEAR
--------------------------------------------------

Bull Case:
<Analysis>

Base Case:
<Analysis>

Bear Case:
<Analysis>

--------------------------------------------------
WHY BUY / HOLD / SELL?
--------------------------------------------------

<Clear explanation of the final recommendation>

--------------------------------------------------
IMPORTANT DISCLAIMER
--------------------------------------------------

This analysis is generated from publicly available information and is for
research and educational purposes only. It is not personalized financial
advice. Investment decisions should consider the investor's objectives,
risk tolerance, time horizon, and independent professional advice.
"""


async def financial_expert(
    symbol: str,
    market_data: MarketData,
    fundamental_result: AgentResult,
    news_result: AgentResult,
    analysis: AgentResult,
) -> AgentResult:
    user_prompt = (
        f"Stock: {symbol} ({market_data.resolved_ticker})\n\n"
        f"=== MARKET DATA ===\n"
        f"Company: {market_data.company_name} | Exchange: {market_data.exchange} | "
        f"Currency: {market_data.currency}\n"
        f"Current price: {market_data.current_price} | Previous close: {market_data.previous_close}\n"
        f"52w range: {market_data.week52_low} - {market_data.week52_high} | "
        f"Market cap: {market_data.market_cap}\n"
        f"{market_data.price_line()}\n\n"
        f"=== FUNDAMENTAL RESEARCH REPORT ===\n"
        f"{fundamental_result.content if fundamental_result.ok else 'Data unavailable.'}\n\n"
        f"=== NEWS RESEARCH REPORT ===\n"
        f"{news_result.content if news_result.ok else 'Data unavailable.'}\n\n"
        f"=== DATA ANALYST REPORT ===\n"
        f"{analysis.content if analysis.ok else 'Data unavailable.'}\n\n"
        "Produce the final report now, following the required structure exactly. "
        f"Use symbol '{symbol}', company name '{market_data.company_name}', "
        f"exchange '{market_data.exchange}', latest price '{market_data.current_price} {market_data.currency}', "
        f"and price timestamp '{market_data.timestamp}' ({market_data.price_line()})."
    )
    return await _run_agent(
        "Financial Expert",
        _FINANCIAL_EXPERT_SYSTEM,
        user_prompt,
        SETTINGS.financial_expert_model,
    )
