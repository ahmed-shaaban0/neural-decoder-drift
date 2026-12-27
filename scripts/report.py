"""Compile paper/report.typ to paper/report.pdf. It reads the tables in results/."""

import typst

from bcidrift.sessions import ROOT

typst.compile(ROOT / "paper" / "report.typ", output=ROOT / "paper" / "report.pdf", root=ROOT)
print("wrote report.pdf")
