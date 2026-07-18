from rag.adapters.edgar.html import html_to_text


def test_tags_are_stripped_and_blocks_become_lines() -> None:
    text = html_to_text("<html><body><p>First para.</p><div>Second para.</div></body></html>")

    assert "First para." in text
    assert "Second para." in text
    assert "<" not in text
    assert text.index("First para.") < text.index("Second para.")


def test_script_and_style_content_is_dropped() -> None:
    text = html_to_text("<style>.x{color:red}</style><script>var a=1;</script><p>Keep me</p>")

    assert text.strip() == "Keep me"


def test_nbsp_and_whitespace_collapse() -> None:
    text = html_to_text("<p>Net&nbsp;&nbsp;revenue    was<br/>strong</p>")

    assert "Net revenue was" in text


def test_table_cells_do_not_glue_together() -> None:
    text = html_to_text("<table><tr><td>Revenue</td><td>1,000</td></tr></table>")

    assert "Revenue 1,000" in text
