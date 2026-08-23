# AI Financial Expert Advisor

A multi-agent stock research and BUY/HOLD/SELL decision-support system, implemented
exactly to the architecture in the spec:

```
Market Data Agent  ─▶  [Company Researcher ‖ News Researcher]  ─▶  Data Analyst  ─▶  Financial Expert
  (yfinance)          (OpenAI + live web search, run concurrently)   (OpenAI)         (OpenAI)
```

## 1. Setup

```bash
cd financial_expert_system
pip install -r requirements.txt
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

## 2. Run

```bash
python main.py RELIANCE --exchange NS
python main.py TCS.NS
python main.py AAPL
python main.py MSFT
```

If a bare symbol resolves on more than one exchange (e.g. it exists on both a US
listing and NSE), the Market Data Agent raises `ExchangeAmbiguousError` and the CLI
asks you to re-run with `--exchange` — it never silently guesses, per the spec's
"if the exchange is ambiguous, ask before proceeding" rule.

Each run prints the final report to stdout and (unless `--no-save`) writes two files
under `./reports/`:

* `<SYMBOL>_<timestamp>.txt` — the final formatted report (exact structure from the spec)
* `<SYMBOL>_<timestamp>_audit.json` — every intermediate agent's raw output, citations,
  model used, and any errors, for auditability

## 3. Architecture / file map

| File | Responsibility |
|---|---|
| `config.py` | All tunables (models, retries, timeouts, web-search depth) — env-overridable |
| `schemas.py` | `MarketData`, `AgentResult`, `PipelineResult` — the structured handoff objects |
| `market_data.py` | **Agent 1**: latest price/fundREADME fields via yfinance; exchange resolution; never fabricates a price |
| `agents.py` | **Agents 2–5**: Company Researcher & News Researcher (OpenAI + native web search tool), Data Analyst, Financial Expert (pure reasoning over prior structured outputs) |
| `orchestrator.py` | Wires the five agents together with the mandated execution order and **true concurrency** for Agents 2 & 3 (`asyncio.gather`) |
| `report.py` | Persists the final report + a full audit trail |
| `main.py` | CLI entry point |

## 4. How the system rules are enforced

* **Never fabricate data** — `market_data.py` leaves fields as `None`/"Data unavailable."
  rather than guessing; both research agents are instructed the same way, and are given
  the live `web_search` tool instead of relying on training-data recall.
* **Parallel research** — Agents 2 & 3 are launched together via `asyncio.gather` inside
  `orchestrator.run_pipeline`; neither awaits the other.
* **Sequential dependencies** — the Data Analyst only runs after both research agents
  resolve; the Financial Expert only runs after the Data Analyst resolves.
* **Source attribution** — web-search citations returned by the API are captured in
  `AgentResult.citations` and saved to the audit JSON; the agents' own prompts also
  require inline dates/sources in the prose report.
* **Consistency checks & evidence scoring** — encoded directly into the Data Analyst's
  system prompt (contradiction flags + the eight 0–100 dimension scores), and the
  Financial Expert is explicitly instructed not to let the score mechanically dictate
  the call.
* **Retries / timeouts / error handling** — every LLM agent call is wrapped with
  `tenacity` exponential-backoff retries and an `asyncio.wait_for` timeout; a failed
  agent produces an `AgentResult` with `.error` set (never a silent empty string) and
  the orchestrator logs it and still returns a best-effort — never fabricated — report.
* **Configurable models/params** — each of the five agents has its own
  `AgentModelConfig` in `config.py`, independently overridable via environment
  variables (e.g. give the Financial Expert a stronger model than the Market Data
  lookups).
* **Disclaimer** — baked into the Financial Expert's required output template, so it
  appears on every report.

## 5. Extending the pipeline

The pipeline is intentionally modular. To add a new agent (Technical Analyst, Macro
Economic, Sector Analyst, Risk Management, Portfolio Manager, Earnings Forecast,
SEC/Regulatory Filing, etc.):

1. Write an `async def your_agent(...) -> AgentResult` in `agents.py`, following the
   `_run_agent(...)` pattern (it already gives you retries + citation extraction).
2. Slot it into `orchestrator.run_pipeline`:
   * add it to the `asyncio.gather(...)` fan-out if it's independent research, or
   * insert it as its own stage between Data Analyst and Financial Expert if it needs
     the Data Analyst's output.
3. Thread its `AgentResult` into the Financial Expert's `user_prompt` in `agents.py` so
   the final call can weigh it.

No changes to `main.py`, `report.py`, or the CLI are needed.

## 6. Notes / limitations

* Market data comes from Yahoo Finance via `yfinance`. It is not tick-level real-time;
  for many exchanges it is delayed. The report always states the price timestamp and,
  if a live price genuinely can't be resolved, says so explicitly rather than guessing.
* Web search quality/coverage for Indian-market news (NSE/BSE filings, exchange
  announcements) depends on what's indexed and reachable at run time — the News
  Researcher is prompted to prefer official filings and major financial publications
  over social media, but you should still spot-check sourcing on anything
  decision-critical before acting on it.
* This tool produces research output, not personalized financial advice — see the
  disclaimer embedded in every report.
