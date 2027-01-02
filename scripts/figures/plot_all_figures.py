# -*- coding: utf-8 -*-
"""Master figure rebuild script for Fig. 2–Fig. 8 (invoked by rebuild.py).

Regenerates all canonical manuscript figures into outputs/figures/
and builds a single combined 7-page proof PDF (Figures_02_to_08_proof.pdf).
Note: Fig. 1 is author-prepared and never auto-generated.
"""
from __future__ import annotations

import os

from pathlib import Path
import subprocess
import sys
import fitz

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"

FIG_STEMS = [
    "Fig02_petrophysics",
    "Fig03_architecture",
    "Fig04_fr_pressure",
    "Fig05_fr_plume",
    "Fig06_fp_injection",
    "Fig07_fp_plume",
    "Fig08_injection_depth",
]


def main() -> None:
    for script in ("plot_fig02_03_04_06.py", "plot_fig05_07_plume.py", "plot_fig08_timedepth.py"):
        subprocess.run([sys.executable, str(HERE / script)], check=True)

    doc = fitz.open()
    for stem in FIG_STEMS:
        pdf_path = OUT / f"{stem}.pdf"
        assert pdf_path.exists(), f"Missing {pdf_path}"
        with fitz.open(pdf_path) as sub:
            doc.insert_pdf(sub)
    doc.save(OUT / "Figures_02_to_08_proof.pdf")
    doc.close()
    print(f"  saved figures/Figures_02_to_08_proof.pdf ({len(FIG_STEMS)} pages)")


if __name__ == "__main__":
    main()
