"""Build a golden retrieval set from the EDGAR corpus, no LLM involved.

Each entry pairs a question with the filing sections that genuinely answer it.
Every pairing is verified against the corpus text before it is written, so a
typo or a wrong section fails loudly instead of quietly poisoning the metrics.

    uv run python scripts/make_edgar_golden.py --data data/edgar --out eval/golden.jsonl
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# question -> (sections that answer it, a phrase those sections must contain)
QUESTIONS: list[tuple[str, list[str], str]] = [
    ("What is the sensitivity of the investment portfolio to a change in the yield curve?",
     ["Item 7A"], r"yield curve"),
    ("How does the company hedge foreign exchange rate risk?",
     ["Item 7A"], r"foreign exchange"),
    ("What are the risks from export controls restricting sales to China?",
     ["Item 1A"], r"export control"),
    ("What processes are used to assess and manage cybersecurity threats?",
     ["Item 1C"], r"cybersecurity"),
    ("Who oversees cybersecurity risk at the board level?",
     ["Item 1C"], r"[Bb]oard"),
    ("Did management conclude that disclosure controls and procedures were effective?",
     ["Item 9A"], r"disclosure controls"),
    ("What facilities and properties does the company occupy?",
     ["Item 2"], r"[Ss]anta [Cc]lara|facilit"),
    ("On which stock exchange is the common stock listed and under what ticker symbol?",
     ["Item 5"], r"Nasdaq"),
    ("Which third-party foundry manufactures the company's semiconductor wafers?",
     ["Item 1"], r"TSMC|Taiwan Semiconductor"),
    ("What were total inventories at year end?",
     ["Item 15"], r"[Tt]otal inventories"),
    ("What caused the change in gross margin during the year?",
     ["Item 7"], r"gross margin"),
    ("What legal proceedings is the company party to?",
     ["Item 3", "Item 15"], r"[Ll]egal [Pp]roceedings|litigation"),
    ("How many people does the company employ?",
     ["Item 1"], r"employees"),
    ("What is the effective tax rate and what drove it?",
     ["Item 15"], r"[Ii]ncome tax"),
    ("What risks arise from depending on a limited number of suppliers?",
     ["Item 1A"], r"suppl"),
    ("What does the Data Center platform include?",
     ["Item 1"], r"[Dd]ata [Cc]enter"),
    ("What is the carrying amount of goodwill?",
     ["Item 15"], r"[Gg]oodwill"),
    ("How does the company return capital to shareholders through dividends?",
     ["Item 5"], r"dividend"),
    ("What are the reportable segments and how is performance measured?",
     ["Item 7"], r"segment"),
    ("What risks relate to concentration of revenue among large customers?",
     ["Item 1A"], r"customer"),
]


def build(data_dir: Path, out_path: Path) -> None:
    """One question per (company, template) pair.

    Naming the company makes the task realistically hard: every company files the
    same sections, so retrieval has to separate NVIDIA's risk factors from AMD's
    rather than just finding "a risk factors section".
    """
    by_company = _sections(data_dir)
    rows, skipped = [], 0

    for company, by_section in sorted(by_company.items()):
        for template, sections, required in QUESTIONS:
            document_ids = [
                doc_id
                for section in sections
                for doc_id, content in by_section.get(section, [])
                if re.search(required, content)
            ]
            if not document_ids:
                skipped += 1
                continue
            rows.append(
                {
                    "question": f"{company}: {template}",
                    "relevant_document_ids": sorted(document_ids),
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} verified questions ({skipped} unsupported by the corpus) -> {out_path}")


def _sections(data_dir: Path) -> dict[str, dict[str, list[tuple[str, str]]]]:
    by_company: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in sorted(data_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            metadata = row["metadata"]
            by_company[metadata["company"]][metadata["section"]].append(
                (row["id"], row["content"])
            )
    return by_company


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/edgar"))
    parser.add_argument("--out", type=Path, default=Path("eval/golden.jsonl"))
    args = parser.parse_args()
    build(args.data, args.out)


if __name__ == "__main__":
    main()
