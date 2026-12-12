"""Minimal Markdown -> HTML for the result reports (headings, paragraphs, lists, pipe tables, code, links, images).

The project has no Markdown package installed and the site must stay offline, so this covers exactly what the
report scripts write. All text is HTML-escaped; ``link`` maps relative hrefs / image sources to site URLs.
"""
from __future__ import annotations

import html
import re
from typing import Callable

_NUM = re.compile(r"^[−\-+]?[\d\s.,]+(%|\s%)?(\s*\[[^\]]*\])?$|^[−\-+]?[\d.,]+\s*±\s*[\d.,]+$")
_INLINE = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)\)"
    r"|\[(?P<text>[^\]]+)\]\((?P<href>[^)\s]+)\)"
    r"|\*\*(?P<b1>.+?)\*\*|__(?P<b2>.+?)__"
    r"|(?<![\w*])\*(?P<i1>[^*\s][^*]*?)\*(?![\w*])|(?<![\w_])_(?P<i2>[^_\s][^_]*?)_(?![\w_])")


def _identity(href: str) -> str:
    return href


def inline(text: str, link: Callable[[str], str] = _identity) -> str:
    out, pos = [], 0
    for m in _INLINE.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        if m.group("code"):
            out.append(f"<code>{html.escape(m.group('code')[1:-1])}</code>")
        elif m.group("src") is not None:
            out.append(f'<img src="{html.escape(link(m.group("src")))}" alt="{html.escape(m.group("alt"))}" '
                       'loading="lazy">')
        elif m.group("href") is not None:
            out.append(f'<a href="{html.escape(link(m.group("href")))}">{inline(m.group("text"), link)}</a>')
        elif m.group("b1") or m.group("b2"):
            out.append(f"<strong>{inline(m.group('b1') or m.group('b2'), link)}</strong>")
        else:
            out.append(f"<em>{inline(m.group('i1') or m.group('i2'), link)}</em>")
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row)]


def _is_sep(row: str) -> bool:
    cells = _cells(row)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def _table(rows: list[str], link) -> str:
    head, body = _cells(rows[0]), [_cells(r) for r in rows[2:]]
    th = "".join(f'<th scope="col">{inline(c, link)}</th>' for c in head)
    trs = []
    for r in body:
        tds = "".join(f'<td class="num">{inline(c, link)}</td>' if _NUM.match(c) else f"<td>{inline(c, link)}</td>"
                      for c in r)
        trs.append(f"<tr>{tds}</tr>")
    return (f'<div class="table-wrap"><table class="data-table"><thead><tr>{th}</tr></thead>'
            f"<tbody>{''.join(trs)}</tbody></table></div>")


def render(text: str, link: Callable[[str], str] = _identity, heading_shift: int = 0) -> str:
    """Markdown text -> HTML string (headings are shifted down by ``heading_shift`` levels)."""
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    i = 0

    def flush():
        if para:
            out.append(f"<p>{'<br>'.join(inline(p, link) for p in para)}</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush()
            i += 1
        elif s.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out.append(f'<pre class="code"><code>{html.escape(chr(10).join(lines[i + 1:j]))}</code></pre>')
            i = j + 1
        elif m := re.match(r"^(#{1,6})\s+(.*?)\s*#*$", s):
            flush()
            level = min(len(m.group(1)) + heading_shift, 6)
            out.append(f"<h{level}>{inline(m.group(2), link)}</h{level}>")
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and _is_sep(lines[i + 1]):
            flush()
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            out.append(_table([l.strip() for l in lines[i:j]], link))
            i = j
        elif re.match(r"^([-*+]|\d+[.)])\s+", s):
            flush()
            ordered = bool(re.match(r"^\d", s))
            items = []
            while i < len(lines) and (m := re.match(r"^\s*([-*+]|\d+[.)])\s+(.*)$", lines[i])):
                items.append(m.group(2))
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                        and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i]):
                    items[-1] += " " + lines[i].strip()
                    i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t, link)}</li>" for t in items) + f"</{tag}>")
        elif s.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<blockquote>{render(chr(10).join(quote), link, heading_shift)}</blockquote>")
        elif re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
            flush()
            out.append("<hr>")
            i += 1
        else:
            para.append(s)
            i += 1
    flush()
    return "\n".join(out)
