"""
CLI entry point for the AI Financial Expert Advisor.

Usage:
    python main.py RELIANCE
    python main.py RELIANCE --exchange NS
    python main.py AAPL
    python main.py TCS.NS          # suffix already disambiguates

If the symbol is ambiguous across exchanges, you'll be prompted to re-run
with an explicit --exchange flag (as the spec requires: ask before
proceeding, don't guess).
"""
from __future__ import annotations

import argparse
import sys

from market_data import ExchangeAmbiguousError
from orchestrator import run_pipeline_sync
from report import save_report


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Financial Expert Advisor")
    parser.add_argument("symbol", help="Stock symbol, e.g. RELIANCE, TCS, INFY, AAPL, MSFT")
    parser.add_argument(
        "--exchange",
        default=None,
        help="Exchange suffix if the symbol is ambiguous, e.g. NS (NSE), BO (BSE), L (LSE)",
    )
    parser.add_argument("--no-save", action="store_true", help="Print only, don't write files to ./reports")
    args = parser.parse_args()

    try:
        result = run_pipeline_sync(args.symbol, args.exchange)
    except ExchangeAmbiguousError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1

    print(result.final_report)

    if not args.no_save:
        path = save_report(result)
        print(f"\n[Saved report to {path}]", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
