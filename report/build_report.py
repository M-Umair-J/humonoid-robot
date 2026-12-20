"""Build the report PDF from the Markdown sections in docs/report/ (both members' parts).

    .venv\\Scripts\\python.exe -m report.build_report

Markdown + LaTeX math -> one HTML page -> PDF, printed by a headless Chrome or Edge (no LaTeX or
Word needed). Text before the first ``---`` line of a section file is an author note and is not
printed. Writes report/report.html and report/report.pdf, and checks the 8-page limit (contributions,
references and appendix do not count). The figures come from ``python -m analysis.plots --report``.

Conventions in the Markdown files:
- ``**Table N. Caption**`` on its own line above a table becomes the table caption;
- an image alone in a paragraph becomes a figure with its alt text as caption;
- ``$$...$$`` is a numbered equation;
- a fenced block ``algorithm <title>`` becomes a numbered algorithm (inline math and bold allowed).
"""

from __future__ import annotations

import html
import itertools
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
AUTHORS = [("Adeel Tahir", "CMS ID: 456257"), ("Umair Javed Khawaja", "CMS ID: 464166")]
ORGANIZATION = ("National University of Sciences and Technology (NUST)<br>"
                "School of Electrical Engineering and Computer Science (SEECS)")
COURSE = "CS-368 Reinforcement Learning, Semester Project Report"
DATE = "December 2026"
ABSTRACT = """This report addresses the control of a simulated 17-joint humanoid in the Gymnasium environment
Humanoid-v4. Soft Actor-Critic (SAC) was implemented from scratch in PyTorch and trained for one million steps
on three seeds. It attains a mean return of 5058, compared with 121 for a random policy and 2905 for PPO, and
agrees with the Stable-Baselines3 reference (5020) and with published results. A sensitivity study identifies the
entropy temperature and the learning rate as the most influential hyperparameters, and a robustness study of 4500
episodes shows tolerance to noise but not to weakened motors. Analysis of the reward reveals that only 11% of the
return comes from forward motion. Doubling the forward reward during training yields an agent that walks 2.2 times
faster and attains a higher return (6226) on the original reward."""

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


def math(latex: str, display: str = "inline") -> str:
    """LaTeX to MathML, with the spacing and accents that latex2mathml leaves out."""
    latex = re.sub(r"\\(log|tanh)(?![\^(a-z])", r"\\\1\\,", latex)
    latex = re.sub(r"(?<=[A-Za-z0-9])\\log", r"\\,\\log", latex)
    latex = re.sub(r"(?<=\d)\\tanh", r"\\,\\tanh", latex)
    latex = re.sub(r"\\sim(?!\\rho)", r"\\;\\sim\\;", latex)
    out = latex_to_mathml(latex, display=display)
    # a minus after an opening bracket, "=" or at the start is a sign, not an operator
    out = re.sub(r"((?:<mrow>|<mo[^>]*>(?:&#x00028;|&#x0005B;|&#x0003D;|\(|\[|=)</mo>))<mo>&#x02212;</mo>",
                 r'\1<mo form="prefix" lspace="0" rspace="0">&#x02212;</mo>', out)
    # the prime glyph is already raised, so a superscript would lift it twice
    out = re.sub(r"<msup>(<mi>[^<]*</mi>)<mi>&#x02032;</mi></msup>", r"<mrow>\1<mtext>&#x02032;</mtext></mrow>", out)
    # draw bars as a rule of the full symbol width
    return re.sub(r'<mover>((?:<mrow>)?<mi)(>[^<]*</mi>(?:</mrow>)?)<mo stretchy="true">&#x000AF;</mo></mover>',
                  r'\1 class="bar"\2', out)


def to_html(text: str) -> str:
    stash: list[str] = []

    def keep(fragment: str) -> str:
        stash.append(fragment)
        return f"@@{len(stash) - 1}@@"

    algorithms = itertools.count(1)

    def algorithm(m: re.Match) -> str:
        lines = []
        for number, line in enumerate(m[2].rstrip().split("\n"), 1):
            content = re.sub(r"\$(.+?)\$", lambda k: math(k[1]), line.strip())
            content = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", content)
            indent = (len(line) - len(line.lstrip())) // 4 * 14
            lines.append(f'<div class="line"><span class="no">{number}</span>'
                         f'<span style="padding-left:{indent}pt">{content}</span></div>')
        return keep(f'<div class="algorithm"><div class="title"><b>Algorithm {next(algorithms)}.</b> {m[1]}</div>'
                    + "".join(lines) + "</div>")

    text = re.sub(r"^```algorithm (.+?)\n(.*?)^```", algorithm, text, flags=re.M | re.S)
    text = re.sub(r"^```.*?\n(.*?)^```", lambda m: keep(f"<pre>{html.escape(m[1])}</pre>"), text,
                  flags=re.M | re.S)
    equations = itertools.count(1)
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(
        f'<div class="eq">{math(m[1], display="block")}<span>({next(equations)})</span></div>'),
        text, flags=re.S)
    text = re.sub(r"\$([^$\n]+(?:\n[^$\n]+)?)\$", lambda m: keep(math(m[1])), text)
    # GitHub starts a list right after a paragraph line; Python-Markdown needs a blank line first
    text = re.sub(r"^(?![-*] |\d+\. |\s|$)(.+)\n(?=[-*] |1\. )", r"\1\n\n", text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    # an image alone in a paragraph becomes a figure; its alt text is the caption
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
                  lambda m: f'<figure class="{Path(m[2]).stem}"><img src="{(SECTIONS / m[2]).resolve().as_uri()}">'
                            f"<figcaption>{re.sub(r'^((?:Figure|Table) [A-Z]?[0-9]+[.:])', r'<b>\1</b>', m[1])}"
                            f"</figcaption></figure>", body)
    body = re.sub(r"<p><strong>(Table [A-Z]?[0-9]+\.) (.*?)</strong></p>\s*<table>",
                  r"<table><caption><b>\1</b> \2</caption>", body)
    for i, fragment in enumerate(stash):
        body = body.replace(f"<p>@@{i}@@</p>", fragment).replace(f"@@{i}@@", fragment)
    return body


def build() -> int:
    main = "\n\n".join(load(name) for name in MAIN)
    back = to_html("\n\n".join(load(name) for name in BACK))
    back = back.replace("<h2>References</h2>", '</section><section class="references"><h2>References</h2>')
    back = back.replace("<h2>Appendix", '</section><section class="appendix"><h2>Appendix')
    authors = "".join(f"<div>{name}<small>{detail}</small></div>" for name, detail in AUTHORS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title>
<style>{(HERE / "report.css").read_text(encoding="utf-8")}</style></head><body>
<header><p class="org">{ORGANIZATION}<br>{COURSE}</p><h1>{TITLE}</h1><div class="authors">{authors}</div>
<p class="date">{DATE}</p><div class="abstract"><b>Abstract</b><p>{ABSTRACT}</p></div></header>
<main>{to_html(main)}</main><section class="back">{back}</section></body></html>"""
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
        # .back starts on a new page, so the main text ends on the page before it
        first_back = next(i for i, p in enumerate(doc) if re.search(r"^Author Contributions\s*$", p.get_text(), re.M))
    print(f"{pdf}: {total} pages, main text {first_back} pages (limit {PAGE_LIMIT})")
    return first_back


if __name__ == "__main__":
    if build() > PAGE_LIMIT:
        sys.exit("Main text is over the page limit.")
