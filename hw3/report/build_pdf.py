"""Build the submission PDF from final_homework3.md (same approach as Homework 2).

Markdown -> HTML, math typeset with KaTeX (loaded from a CDN, so the build needs internet access), printed to
PDF with headless Google Chrome (macOS path below).

    uv run --no-project --isolated --python 3.13 --with-requirements requirements-lock.txt python report/build_pdf.py
"""
from pathlib import Path
import html
import re
import subprocess
import tempfile

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report/final_homework3.md"
TARGET = ROOT / "Homework3_61547048S_黃竑喆.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
KATEX = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9"

CSS = """
@page { size: A4; margin: 15mm 16mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 10.8pt; line-height: 1.3; color: #111; }
h1 { font-size: 24pt; margin: 0 0 8pt; }
h2 { font-size: 15pt; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 12.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; }
ul, ol { margin: 0 0 7pt; padding-left: 18pt; } li { margin-bottom: 3pt; }
code { font-size: 9.5pt; }
pre { background: #f5f6f7; padding: 5pt 7pt; font-size: 9pt; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; break-inside: avoid; }
th, td { padding: 2pt 5pt; border-bottom: 0.5pt solid #cbd2d9; }
thead th { border-top: 0.5pt solid #718096; border-bottom: 0.5pt solid #718096; background: #f0f3f5; }
tr { break-inside: avoid; }
figure { margin: 6pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 9.5pt; margin-top: 3pt; text-align: left; }
.katex-display { margin: 7pt 0; break-inside: avoid; overflow: visible; }
.katex { white-space: nowrap; }
.keep { break-after: avoid; }
a { color: #1a4f9c; text-decoration: underline; overflow-wrap: anywhere; }
"""


def render(text):
    math = []

    def stash(match):
        math.append(match.group(0))
        return f"@@MATH{len(math) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", stash, text, flags=re.S)
    text = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", stash, text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return re.sub(r"@@MATH(\d+)@@", lambda m: html.escape(math[int(m.group(1))]), body)


def main():
    body = render(SOURCE.read_text())
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<base href="{(ROOT / 'report').as_uri()}/">
<title>Homework 3 — 黃竑喆 — 61547048S</title>
<link rel="stylesheet" href="{KATEX}/katex.min.css"><style>{CSS}</style>
<script defer src="{KATEX}/katex.min.js"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js"></script>
<script>document.addEventListener('DOMContentLoaded',()=>renderMathInElement(document.body,
{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],throwOnError:true}}));</script>
</head><body>{body}</body></html>"""
    with tempfile.TemporaryDirectory(prefix="hw3-pdf-") as tmp:
        page_path = Path(tmp) / "report.html"
        page_path.write_text(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        "--virtual-time-budget=20000", f"--print-to-pdf={TARGET}", page_path.as_uri()],
                       check=True, capture_output=True)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
