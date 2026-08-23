"""
Report persistence helpers. The Financial Expert agent already produces the
final report text in the required format; this module just handles saving
it (plus the raw intermediate agent outputs, for auditability/debugging)
to disk.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from schemas import PipelineResult


def save_report(result: PipelineResult, output_dir: str = "reports") -> str:
    os.makedirs(output_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"{result.symbol}_{stamp}"

    report_path = os.path.join(output_dir, f"{base}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(result.final_report)

    audit_path = os.path.join(output_dir, f"{base}_audit.json")
    audit = {
        "symbol": result.symbol,
        "market_data": vars(result.market_data),
        "fundamental_research": {
            "content": result.fundamental_research.content,
            "citations": result.fundamental_research.citations,
            "error": result.fundamental_research.error,
            "model": result.fundamental_research.model,
        },
        "news_research": {
            "content": result.news_research.content,
            "citations": result.news_research.citations,
            "error": result.news_research.error,
            "model": result.news_research.model,
        },
        "data_analyst": {
            "content": result.data_analyst.content,
            "error": result.data_analyst.error,
            "model": result.data_analyst.model,
        },
        "financial_expert": {
            "content": result.financial_expert.content,
            "error": result.financial_expert.error,
            "model": result.financial_expert.model,
        },
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, default=str)

    return report_path
