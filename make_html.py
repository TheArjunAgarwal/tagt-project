"""Exports the companion notebook Report.ipynb to Report.html.

The report itself is the LaTeX document report/main.tex (built by report/build.py into Report.pdf).
Run after build_report.py:
    python make_html.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
subprocess.run([sys.executable, "-m", "nbconvert", "--to", "html", str(HERE / "Report.ipynb")], check=True)
print("wrote", HERE / "Report.html")
