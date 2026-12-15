"""Reports as pages: the Markdown the reports are written in, as self-contained HTML (FR-EVA-11).

A report is read by people who are not developers: a planner, a purchasing
manager. A Markdown file opens as raw text on their machine; an HTML file
opens in the browser, with its tables drawn, and prints. The page is one
file: its style is inside, it runs no script and fetches nothing.

Only the Markdown the reports use is understood: headings, paragraphs,
tables, lists, quotations, code, bold and links. Everything else is escaped,
so that a text coming from the data (an item description) cannot put markup
into the page.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

_STYLE = """
:root { color-scheme: light; }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5; color: #1c1c1c; background: #ffffff;
  max-width: 72rem; margin: 2rem auto; padding: 0 1.5rem;
}
h1 { font-size: 1.7rem; border-bottom: 2px solid #d0d7de; padding-bottom: 0.3rem; }
h2 {
  font-size: 1.3rem; margin-top: 2.2rem;
  border-bottom: 1px solid #d0d7de; padding-bottom: 0.2rem;
}
h3 { font-size: 1.1rem; margin-top: 1.6rem; }
table {
  border-collapse: collapse; margin: 1rem 0; font-size: 0.92rem;
  display: block; overflow-x: auto;
}
th, td {
  border: 1px solid #d0d7de; padding: 0.35rem 0.6rem;
  text-align: left; vertical-align: top;
}
th { background: #f3f5f7; }
tr:nth-child(even) td { background: #fafbfc; }
code {
  font-family: ui-monospace, Consolas, monospace; font-size: 0.9em;
  background: #f3f5f7; padding: 0.1em 0.3em; border-radius: 3px;
}
pre { background: #f3f5f7; padding: 0.8rem 1rem; overflow-x: auto; border-radius: 4px; }
pre code { background: none; padding: 0; }
blockquote { margin: 1rem 0; padding: 0.2rem 1rem; border-left: 4px solid #d0d7de; color: #444; }
@media print { body { margin: 0; max-width: none; } table { display: table; } }
"""

_LIST_ITEM = re.compile(r"(- |\d+\. )")
_HEADING = re.compile(r"(#{1,6}) (.*)")
_TABLE_RULE = re.compile(r"\|?[\s:|-]+\|?")


def _inline(text: str) -> str:
    """Bold, code and links inside a line; everything else escaped."""
    pieces = []
    for piece in re.split(r"(`[^`]+`)", html.escape(text, quote=True)):
        if len(piece) > 2 and piece.startswith("`") and piece.endswith("`"):
            pieces.append(f"<code>{piece[1:-1]}</code>")
            continue
        piece = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", piece)
        piece = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', piece)
        pieces.append(piece)
    return "".join(pieces)


def _cells(row: str) -> list[str]:
    inner = row.strip()
    inner = inner[1:] if inner.startswith("|") else inner
    inner = inner[:-1] if inner.endswith("|") and not inner.endswith("\\|") else inner
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", inner)]


def _table(rows: list[str]) -> str:
    head, body = rows[0], rows[1:]
    if body and _TABLE_RULE.fullmatch(body[0].strip()):
        body = body[1:]
    out = ["<table>", "<thead><tr>"]
    out.extend(f"<th>{_inline(cell)}</th>" for cell in _cells(head))
    out.append("</tr></thead>")
    out.append("<tbody>")
    for row in body:
        out.append("<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in _cells(row)) + "</tr>")
    out.extend(["</tbody>", "</table>"])
    return "\n".join(out)


def _starts_block(line: str) -> bool:
    return bool(
        line.startswith(("|", "```", "> "))
        or _HEADING.fullmatch(line)
        or _LIST_ITEM.match(line)
        or not line.strip()
    )


def markdown_body(markdown: str) -> str:
    """The HTML of a report's Markdown, without the page around it."""
    lines = markdown.splitlines()
    blocks: list[str] = []
    at = 0
    while at < len(lines):
        line = lines[at]
        if not line.strip():
            at += 1
        elif line.startswith("```"):
            end = at + 1
            while end < len(lines) and not lines[end].startswith("```"):
                end += 1
            code = html.escape("\n".join(lines[at + 1 : end]))
            blocks.append(f"<pre><code>{code}</code></pre>")
            at = end + 1
        elif heading := _HEADING.fullmatch(line):
            level = len(heading[1])
            blocks.append(f"<h{level}>{_inline(heading[2])}</h{level}>")
            at += 1
        elif line.startswith("|"):
            end = at
            while end < len(lines) and lines[end].startswith("|"):
                end += 1
            blocks.append(_table(lines[at:end]))
            at = end
        elif _LIST_ITEM.match(line):
            tag = "ul" if line.startswith("- ") else "ol"
            items: list[str] = []
            while at < len(lines) and lines[at].strip():
                if _LIST_ITEM.match(lines[at]):
                    items.append(_LIST_ITEM.sub("", lines[at], count=1))
                elif lines[at].startswith(" "):
                    items[-1] += " " + lines[at].strip()
                else:
                    break
                at += 1
            listed = "".join(f"<li>{_inline(item)}</li>" for item in items)
            blocks.append(f"<{tag}>{listed}</{tag}>")
        elif line.startswith("> "):
            quoted: list[str] = []
            while at < len(lines) and lines[at].startswith(">"):
                quoted.append(lines[at][1:].strip())
                at += 1
            blocks.append(f"<blockquote><p>{_inline(' '.join(quoted))}</p></blockquote>")
        else:
            text = [line.strip()]
            at += 1
            while at < len(lines) and not _starts_block(lines[at]):
                text.append(lines[at].strip())
                at += 1
            blocks.append(f"<p>{_inline(' '.join(text))}</p>")
    return "\n".join(blocks)


def markdown_to_html(markdown: str, title: str) -> str:
    """A whole page: the report, its style, and nothing fetched from anywhere."""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        f"{markdown_body(markdown)}\n</body>\n</html>\n"
    )


def write_page(markdown: str, markdown_path: Path) -> Path:
    """Write the page of a report beside its Markdown file, and return its path.

    The title is the report's first heading, or the file's name without one.
    """
    first = next((line for line in markdown.splitlines() if line.startswith("# ")), None)
    title = first[2:].strip() if first is not None else markdown_path.stem
    path = markdown_path.with_suffix(".html")
    path.write_text(markdown_to_html(markdown, title), encoding="utf-8", newline="\n")
    return path
