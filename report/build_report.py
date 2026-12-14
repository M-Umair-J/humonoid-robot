"""Build the report PDF from the Markdown sections in docs/report/ (both members' parts).

    .venv\\Scripts\\python.exe -m report.build_report

Markdown + LaTeX math -> one HTML page -> PDF, printed by a headless Chrome or Edge (no LaTeX or
Word needed). Text before the first ``---`` line of a section file is an author note and is not
printed. Writes report/report.html and report/report.pdf, and checks the 8-page limit (references
and appendix do not count).
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

import markdown
from latex2mathml.converter import convert as latex_to_mathml

HERE = Path(__file__).resolve().parent
SECTIONS = HERE.parent / "docs" / "report"
MAIN = ["introduction.md", "methodology.md", "results.md", "challenges.md", "insights_conclusion.md"]
BACK = ["references_appendix.md"]
PAGE_LIMIT = 8

TITLE = "Learning to Walk: Soft Actor-Critic on Humanoid-v4"
AUTHORS = "Group members: [Member A name, ID] · [Member B name, ID]"
COURSE = "CS-368 Reinforcement Learning, SEECS, NUST · December 2026"

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def load(name: str) -> str:
    """Read a section without its author note (everything up to the first ``---`` line)."""
    text = (SECTIONS / name).read_text(encoding="utf-8")
    return re.split(r"^---\s*$", text, maxsplit=1, flags=re.M)[-1]


def to_html(text: str) -> str:
    stash: list[str] = []

    def keep(fragment: str) -> str:
        stash.append(fragment)
        return f"@@{len(stash) - 1}@@"

    text = re.sub(r"^```.*?\n(.*?)^```", lambda m: keep(f"<pre>{html.escape(m[1])}</pre>"), text,
                  flags=re.M | re.S)
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(latex_to_mathml(m[1], display="block")), text, flags=re.S)
    text = re.sub(r"\$([^$\n]+(?:\n[^$\n]+)?)\$", lambda m: keep(latex_to_mathml(m[1])), text)
    # GitHub starts a list right after a paragraph line; Python-Markdown needs a blank line first
    text = re.sub(r"^(?![-*] |\d+\. |\s|$)(.+)\n(?=[-*] |1\. )", r"\1\n\n", text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    # an image alone in a paragraph becomes a figure; its alt text is the caption
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
                  lambda m: f'<figure class="{Path(m[2]).stem}"><img src="{(SECTIONS / m[2]).resolve().as_uri()}">'
                            f"<figcaption>{re.sub(r'^((?:Figure|Table) [A-Z]?[0-9]+[.:])', r'<b>\1</b>', m[1])}"
                            f"</figcaption></figure>", body)
    for i, fragment in enumerate(stash):
        body = body.replace(f"<p>@@{i}@@</p>", fragment).replace(f"@@{i}@@", fragment)
    return body


def build() -> int:
    main = "\n\n".join(load(name) for name in MAIN)
    back = "\n\n".join(load(name) for name in BACK)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title>
<style>{(HERE / "report.css").read_text(encoding="utf-8")}</style></head><body>
<header><h1>{TITLE}</h1><p>{AUTHORS}</p><p>{COURSE}</p></header>
<main>{to_html(main)}</main><section class="back">{to_html(back)}</section></body></html>"""
    source, pdf = HERE / "report.html", HERE / "report.pdf"
    source.write_text(page, encoding="utf-8")

    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        sys.exit(f"No Chrome or Edge found. Open {source} in a browser and print it to PDF.")
    pdf.unlink(missing_ok=True)
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", source.as_uri()], check=True, capture_output=True, timeout=120)

    import pymupdf

    with pymupdf.open(pdf) as doc:
        total = len(doc)
        # .back starts on a new page, so the main text ends on the page before "References"
        first_back = next(i for i, p in enumerate(doc) if re.search(r"^References\s*$", p.get_text(), re.M))
    print(f"{pdf}: {total} pages, main text {first_back} pages (limit {PAGE_LIMIT})")
    return first_back


if __name__ == "__main__":
    if build() > PAGE_LIMIT:
        sys.exit("Main text is over the page limit.")
