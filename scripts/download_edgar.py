"""Download SEC filings and write ingestion-ready JSONL, one file per ticker.

    set EDGAR_USER_AGENT=Your Name you@example.com   # or put it in .env
    uv run python scripts/download_edgar.py --tickers NVDA,AMD --since 2023 --out data/edgar
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from rag.adapters.edgar.client import EdgarClient
from rag.adapters.edgar.filings import FilingRef, select_filings
from rag.adapters.edgar.html import html_to_text
from rag.adapters.edgar.sections import Section, split_sections

DEFAULT_TICKERS = "AAPL,MSFT,NVDA,AMZN,GOOGL,META,AMD,INTC,QCOM,ORCL"


async def download(tickers: list[str], forms: set[str], since: int, out_dir: Path) -> None:
    client = EdgarClient(user_agent=os.environ["EDGAR_USER_AGENT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        ciks = await client.company_ciks()
        for ticker in tickers:
            await _download_company(client, ticker, ciks[ticker], forms, since, out_dir)
    finally:
        await client.aclose()


async def _download_company(
    client: EdgarClient, ticker: str, cik: int, forms: set[str], since: int, out_dir: Path
) -> None:
    filings = select_filings(await client.submissions(cik), forms=forms, since_year=since)
    rows: list[dict[str, Any]] = []
    unsplit = 0
    for filing in filings:
        html = await client.filing_html(cik, filing.accession, filing.primary_document)
        text = html_to_text(html)
        sections = split_sections(text)
        if not sections:
            unsplit += 1
            sections = [Section(item="full", title="Full filing", text=text)]
        rows.extend(_rows(ticker, cik, filing, sections))
    path = out_dir / f"{ticker}.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    note = f" ({unsplit} kept whole — no Item structure found)" if unsplit else ""
    print(f"{ticker}: {len(filings)} filings -> {len(rows)} sections{note} -> {path}")


def _rows(
    ticker: str, cik: int, filing: FilingRef, sections: list[Section]
) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{ticker}:{filing.accession}:item-{section.item}",
            "content": section.text,
            "metadata": {
                "company": ticker,
                "cik": cik,
                "form_type": filing.form,
                "filing_date": filing.filing_date,
                "fiscal_year": filing.fiscal_year,
                "section": f"Item {section.item}",
                "section_title": section.title,
            },
        }
        for section in sections
    ]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", default=DEFAULT_TICKERS)
    parser.add_argument("--forms", default="10-K,10-Q")
    parser.add_argument("--since", type=int, default=2023)
    parser.add_argument("--out", type=Path, default=Path("data/edgar"))
    args = parser.parse_args()
    asyncio.run(
        download(
            tickers=[t.strip().upper() for t in args.tickers.split(",")],
            forms={f.strip().upper() for f in args.forms.split(",")},
            since=args.since,
            out_dir=args.out,
        )
    )


if __name__ == "__main__":
    main()
