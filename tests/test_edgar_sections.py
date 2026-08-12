from rag.adapters.edgar.sections import split_sections

FILING = """
UNITED STATES SECURITIES AND EXCHANGE COMMISSION
FORM 10-K

TABLE OF CONTENTS
Item 1. Business
Item 1A. Risk Factors
Item 7. Management's Discussion and Analysis
Item 8. Financial Statements

Item 1. Business
We design graphics processors and full-stack computing platforms.
Our products serve data center, gaming, and automotive markets.
""" + "More business narrative. " * 30 + """

Item 1A. Risk Factors
Demand may fluctuate significantly due to macroeconomic conditions.
""" + "More risk narrative. " * 30 + """

Item 7. Management's Discussion and Analysis
Revenue increased 61% year over year driven by data center growth.
""" + "More MD&A narrative. " * 30


def test_toc_entries_are_not_treated_as_sections() -> None:
    sections = split_sections(FILING)

    business = next(s for s in sections if s.item == "1")
    assert "graphics processors" in business.text


def test_sections_come_back_in_document_order_with_items() -> None:
    sections = split_sections(FILING)

    assert [s.item for s in sections] == ["1", "1A", "7"]


def test_section_text_stops_at_the_next_heading() -> None:
    sections = split_sections(FILING)

    business = next(s for s in sections if s.item == "1")
    assert "Demand may fluctuate" not in business.text


def test_tiny_fragments_are_dropped() -> None:
    text = "Item 1. Business\nShort.\n\nItem 2. Properties\n" + "Real content here. " * 30

    sections = split_sections(text)

    assert [s.item for s in sections] == ["2"]


def test_titles_are_captured() -> None:
    sections = split_sections(FILING)

    assert sections[1].title == "Risk Factors"


def test_index_only_at_the_end_of_the_document_is_not_mistaken_for_structure() -> None:
    """Some filers list every Item as a back-of-document index, leaving the body
    unheaded. Matching that index would silently discard the whole filing."""
    body = "Substantive narrative about the business. " * 2000
    index = "\n".join(f"Item {n}. Some Heading" for n in range(1, 17))
    trailing = "Form 10-K Summary. " * 40

    sections = split_sections(f"{body}\n\n{index}\n\n{trailing}")

    assert sections == []


def test_partial_structure_below_the_coverage_floor_is_rejected() -> None:
    body = "Unheaded narrative text that dominates the filing. " * 3000
    tail = "Item 16. Form 10-K Summary\n" + "Summary content here. " * 50

    sections = split_sections(f"{body}\n\n{tail}")

    assert sections == []
