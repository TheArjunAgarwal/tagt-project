"""Builds the LaTeX report: tables from the CSVs, then main.tex -> main.pdf -> ../Report.pdf.

Run after the experiments and after build_report.py (which draws the figures):
    python report/build.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "make_tables.py")], check=True)
for _ in range(3):  # three times, so cross-references and the table of contents are resolved
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
shutil.copy(HERE / "main.pdf", HERE.parent / "Report.pdf")
print("wrote", HERE.parent / "Report.pdf")
