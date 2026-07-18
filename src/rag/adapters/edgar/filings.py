"""Picking filings out of EDGAR's per-company submissions JSON."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FilingRef:
    form: str
    accession: str
    primary_document: str
    filing_date: str
    report_date: str

    @property
    def fiscal_year(self) -> int:
        return int(self.report_date[:4])


def select_filings(
    submissions: dict[str, Any], forms: set[str], since_year: int
) -> list[FilingRef]:
    recent = submissions["filings"]["recent"]
    rows = zip(
        recent["form"],
        recent["accessionNumber"],
        recent["primaryDocument"],
        recent["filingDate"],
        recent["reportDate"],
        strict=True,
    )
    filings = [FilingRef(*row) for row in rows]
    return [f for f in filings if f.form in forms and f.fiscal_year >= since_year]
