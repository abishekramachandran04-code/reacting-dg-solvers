# Reference provenance

These data were extracted from the published PDF, not generated with Cantera.
The verified local source is
`tmp/pdfs/literature_20261027/lv2014.pdf` (Lv & Ihme, JCP 270, 2014).
See metadata.json for SHA-256 and the calibrated plot axes. Only continuous DG
curves and filled DG speed symbols are used; open Cantera symbols are excluded.

The CSV values are digitized approximations, not author-supplied exact arrays.
Temperature: Fig. 25(a), blue phi=1. OH: Fig. 24(a), black reference.
The Fig. 25(b) curve is archived under its literal HO2 label. Its variable
identity needs clarification and is excluded from automatic comparison.

Reproducible extraction, with pdfplumber and NumPy installed:

```bash
python3 verification/ihme/extract_paper.py ../tmp/pdfs/literature_20261027/lv2014.pdf
```

The figures' curves and axes were visually checked. The selected phi=1 speed
symbol gives approximately 3.26 +/- 0.01 m/s.

Revision checks: Python syntax and Release benchmark build passed. Four-rank,
16-cell, degree-3 fresh/products initialization completed with **zero evolution
steps** and zero initial species-correction cells in
`verification/results/ihme_pilot_20261028_060335_641589`.
The previous long run was only reanalyzed; no new flame evolution was launched.
Boundary/data equivalence to the paper is still unverified.
