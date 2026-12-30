# ACM TOPS submission — package and open items

The package is in `submit/tops/`, built by
`python src/scripts/build_submission_package.py` after `paper\build.bat`. The
script stops if the manuscript and supplement exceed 30 pages together. The
earlier package for IEEE TIFS is still in `submit/`, and its form answers are in
`docs/archived/00_MANIFEST_tifs_20261013.md`. Working history is in
`docs/progress.md`.

## Files

| File | Upload as | Contents |
|---|---|---|
| `01_manuscript.pdf` | Main document | 23 pages |
| `02_supplementary.pdf` | Supplementary material for review | 7 pages, Table 6 and Eq. (8) onwards |
| `03_prior_decisions.pdf` | Supporting document | answers to TIFS and TOMM, the TOMM reviews and the version reviewed there, 36 pages |
| `main.zip` | Manuscript LaTeX source | 7 files |
| `supplementary.zip` | Supplement LaTeX source | 9 files, including `main.aux` |
| `04_code.zip` | Code, if the form accepts it | 158 files, no manuscript text, no data |
| `figs.zip` | Figures, if the form asks | `fig_axes.png` |
| `cover_letter.txt` | Cover letter | discloses both earlier decisions and both preprints |

Checked 2026-12-30 from each archive extracted into an empty directory:
`main.zip` and `supplementary.zip` compile to 23 and 7 pages with no undefined
reference. `04_code.zip` with the evidence linked in reports `750 claims: 750
verified, 0 mismatched`, exit 0. In the authoring repository all 906 claims
verify. The R18 numbers are not in that registry.

## Before upload — authors

1. **Confirm the venue rules in a browser**; the ACM site refuses automated
   access. The 30-page total comes from an old page of the journal and has not
   been confirmed. Check also anonymity, charges, and whether a paper rejected
   by TOMM and TIFS may be submitted. The PDFs name the authors; for an
   anonymous copy add the `anonymous` class option, and remove the capsule and
   dataset links from the title footnote.
2. **Update the IEEE DataPort deposit** (doi 10.21227/jnr0-jm15) with
   `src/exports/r18_panel/` and the rebuilt
   `paper/backup/supplementary_extended.pdf` (19 pages). The supplement points
   to that report for tables that were moved out of it, so the deposited copy is
   out of date until this is done.
3. **Update the Code Ocean capsule** to the code in `04_code.zip`.
4. **All authors approve** the final PDFs and the cover letter.
