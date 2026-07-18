from rag.adapters.edgar.filings import select_filings

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-K", "8-K", "10-Q", "10-K"],
            "accessionNumber": [
                "0000000001-25-000001",
                "0000000001-25-000002",
                "0000000001-24-000003",
                "0000000001-20-000004",
            ],
            "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
            "filingDate": ["2025-02-01", "2025-01-15", "2024-11-01", "2020-02-01"],
            "reportDate": ["2025-01-26", "2025-01-10", "2024-10-27", "2020-01-26"],
        }
    }
}


def test_keeps_only_requested_forms() -> None:
    filings = select_filings(SUBMISSIONS, forms={"10-K", "10-Q"}, since_year=2019)

    assert [f.form for f in filings] == ["10-K", "10-Q", "10-K"]


def test_since_year_cuts_old_filings() -> None:
    filings = select_filings(SUBMISSIONS, forms={"10-K"}, since_year=2024)

    assert [f.accession for f in filings] == ["0000000001-25-000001"]


def test_carries_document_and_dates() -> None:
    (filing,) = select_filings(SUBMISSIONS, forms={"10-Q"}, since_year=2024)

    assert filing.primary_document == "c.htm"
    assert filing.filing_date == "2024-11-01"
    assert filing.fiscal_year == 2024
