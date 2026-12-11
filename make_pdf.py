"""Exports Report.ipynb -> Report.html -> Report.pdf (via headless Chrome).

Run after build_report.py:
    python make_pdf.py
Same pipeline as Assignments 3 and 4.
"""
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
NBCONVERT = r"C:\Users\ADMIN\AppData\Local\Programs\Python\Python314\Scripts\jupyter-nbconvert.exe"

PRINT_CSS = """<style>
@page { size: A4; margin: 12mm 11mm; }
@media print {
  pre { white-space: pre-wrap !important; overflow-wrap: anywhere; }
  .jp-InputArea-editor pre, .highlight pre { font-size: 9.5px; }
  .jp-OutputArea-output pre { font-size: 9px; }
  .jp-RenderedMarkdown table { font-size: 12px; }
  .jp-RenderedHTMLCommon .dataframe { font-size: 10.5px; }
  img { max-width: 100% !important; height: auto !important; break-inside: avoid; }
  h1, h2, h3, h4 { break-after: avoid; }
  blockquote { break-inside: avoid; }
}
</style>"""

subprocess.run([NBCONVERT, "--to", "html", str(HERE / "Report.ipynb")], check=True)
html = (HERE / "Report.html").read_text(encoding="utf-8").replace("</head>", PRINT_CSS + "\n</head>", 1)

with tempfile.TemporaryDirectory() as tmp:
    tmp_html = Path(tmp) / "print.html"
    tmp_html.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=30000", "--run-all-compositor-stages-before-draw",
                    f"--print-to-pdf={HERE / 'Report.pdf'}", tmp_html.as_uri()],
                   check=True, capture_output=True)
print("wrote", HERE / "Report.pdf")
