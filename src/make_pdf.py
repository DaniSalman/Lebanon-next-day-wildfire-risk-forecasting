"""Render report/report.md to a print-ready PDF.

Converts the Markdown to styled HTML, embeds the two key figures as base64 so
the file is self-contained, then drives headless Edge/Chrome to print it.

Usage:  python src/make_pdf.py
"""
import base64
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "report" / "report.md"
HTML = ROOT / "report" / "report.html"
PDF = ROOT / "report" / "report.pdf"
FIGURES = ROOT / "results" / "figures"

# Figures worth the page space: the headline result and the robustness finding.
INLINE_FIGURES = [
    ("capture_curve.png",
     "Figure 1. Share of fires reached against share of cell-days patrolled, "
     "test period 2024-2025. Dashed line is random targeting."),
    ("conflict_confound.png",
     "Figure 2. Fire cell-days by year. The 2024 spike is confined to South "
     "Lebanon, consistent with conflict ignitions rather than weather."),
]

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 16mm 17mm; }
body { font-family: "Georgia","Times New Roman",serif; font-size: 10pt;
       line-height: 1.45; color: #111; margin: 0; }
h1 { font-size: 16pt; line-height: 1.25; margin: 0 0 2pt; }
h2 { font-size: 11.5pt; margin: 13pt 0 4pt; padding-bottom: 2pt;
     border-bottom: 1px solid #ccc; page-break-after: avoid; }
h3 { font-size: 10.5pt; margin: 9pt 0 3pt; page-break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; }
ul { margin: 0 0 6pt; padding-left: 16pt; }
li { margin-bottom: 3pt; }
code { font-family: "Consolas",monospace; font-size: 9pt;
       background: #f2f2f2; padding: 0 2px; border-radius: 2px; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt;
        font-size: 8.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; text-align: left; }
th { background: #eee; font-weight: bold; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
hr { border: none; border-top: 1px solid #ccc; margin: 10pt 0; }
figure { margin: 8pt 0; page-break-inside: avoid; text-align: center; }
figure img { width: 78%; }
figcaption { font-size: 8.2pt; color: #444; margin-top: 3pt;
             text-align: left; font-style: italic; }
.byline { font-size: 9.5pt; color: #444; margin-bottom: 10pt; }
"""


def embed(name: str) -> str:
    data = base64.b64encode((FIGURES / name).read_bytes()).decode()
    return f"data:image/png;base64,{data}"


def repo_url() -> str:
    """Browsable GitHub URL for the 'origin' remote, so the footer can never
    go stale. Handles both HTTPS and SSH remote forms."""
    try:
        url = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        url = ""
    if not url:
        return "(no git remote configured yet)"
    if url.startswith("git@"):                      # git@github.com:user/repo.git
        url = "https://" + url[4:].replace(":", "/", 1)
    return url.removesuffix(".git")


def main() -> None:
    if not MD.exists():
        raise SystemExit(f"{MD} missing")

    source = MD.read_text(encoding="utf-8").replace("REPO_URL", repo_url())
    body = markdown.markdown(
        source, extensions=["tables", "attr_list", "sane_lists"],
    )

    figs = "".join(
        f'<figure><img src="{embed(name)}"/><figcaption>{cap}</figcaption></figure>'
        for name, cap in INLINE_FIGURES
        if (FIGURES / name).exists()
    )
    # Drop the figure-index table at the end and append real figures instead.
    # The trailing repo-URL footer lives after that heading, so re-add it here
    # rather than losing it with the table.
    marker = "<h3>Figures</h3>"
    if marker in body:
        body = body.split(marker)[0]
    body += ("<h2>Figures</h2>" + figs
             + f'<hr/><p class="byline"><em>Code and figures: '
               f'{repo_url()}</em></p>')

    HTML.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )

    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        print(f"No Edge/Chrome found. Open {HTML} and print to PDF manually.")
        return

    subprocess.run(
        [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={PDF}", HTML.as_uri()],
        check=True, capture_output=True, timeout=180,
    )
    size = PDF.stat().st_size / 1024
    print(f"wrote {PDF}  ({size:.0f} KB)")


if __name__ == "__main__":
    main()
