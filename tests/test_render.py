"""Reports as self-contained HTML pages (FR-EVA-11)."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from replenishlab.render import markdown_body, markdown_to_html, write_page

REPORT = """# Evaluation report: acme

- Items: 40
- Seed: 0, and a `code` word

## 1. Headline

A paragraph that runs over
two lines, with **bold** words and a [link](https://example.org/page).

| Policy | Cost per day | Note |
|---|---|---|
| Newsvendor rule, tuned | 164.64 | a \\| b |
| Base-stock, tuned | 188.82 |  |

1. first step
2. second step,
   continued

> A remark.

```
replenishlab backtest FOLDER
```
"""


class Tags(HTMLParser):
    """Counts tags and checks that each one opened is closed, in order."""

    VOID = frozenset({"meta", "br", "hr", "img", "link"})

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.seen: dict[str, int] = {}
        self.balanced = True
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.seen[tag] = self.seen.get(tag, 0) + 1
        if tag == "a":
            self.links.extend(value or "" for name, value in attrs if name == "href")
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.open or self.open.pop() != tag:
            self.balanced = False


def parsed(page: str) -> Tags:
    tags = Tags()
    tags.feed(page)
    tags.close()
    return tags


def test_a_report_becomes_a_page_with_its_tables_and_lists() -> None:
    page = markdown_to_html(REPORT, "Evaluation report: acme")
    tags = parsed(page)
    assert tags.balanced and tags.open == []
    assert tags.seen["h1"] == 1 and tags.seen["h2"] == 1
    assert tags.seen["table"] == 1 and tags.seen["th"] == 3 and tags.seen["td"] == 6
    assert tags.seen["ul"] == 1 and tags.seen["ol"] == 1 and tags.seen["li"] == 4
    assert tags.seen["blockquote"] == 1 and tags.seen["pre"] == 1
    assert tags.links == ["https://example.org/page"]
    assert "<title>Evaluation report: acme</title>" in page
    assert "<strong>bold</strong>" in page
    assert "<code>code</code>" in page
    assert "<td>a | b</td>" in page  # an escaped bar is a bar, not a new cell
    assert "<p>A paragraph that runs over two lines" in page
    assert "<li>second step, continued</li>" in page
    assert "replenishlab backtest FOLDER" in page


def test_a_page_is_one_file_that_fetches_and_runs_nothing() -> None:
    tags = parsed(markdown_to_html(REPORT, "t"))
    assert "script" not in tags.seen
    assert "link" not in tags.seen and "img" not in tags.seen and "iframe" not in tags.seen
    assert tags.seen["style"] == 1


def test_text_from_the_data_cannot_put_markup_into_the_page() -> None:
    """An item description is the company's text: it is shown, never interpreted."""
    hostile = (
        "| Item | Description |\n|---|---|\n"
        '| A-1 | <script>alert(1)</script> <img src=x onerror="go()"> |\n\n'
        "A [link](javascript:alert(1)) and `<b>code</b>`.\n"
    )
    body = markdown_body(hostile)
    tags = parsed(body)
    assert "script" not in tags.seen and "img" not in tags.seen and "b" not in tags.seen
    assert tags.links == []  # only http and https links become links
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "<code>&lt;b&gt;code&lt;/b&gt;</code>" in body


def test_the_page_is_written_beside_the_markdown(tmp_path: Path) -> None:
    markdown_path = tmp_path / "evaluation_report.md"
    page = write_page(REPORT, markdown_path)
    assert page == tmp_path / "evaluation_report.html"
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert "<title>Evaluation report: acme</title>" in text
    untitled = write_page("No heading here.\n", tmp_path / "notes.md")
    assert "<title>notes</title>" in untitled.read_text(encoding="utf-8")
