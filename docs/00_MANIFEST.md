# ACM TOPS submission — package and open items

The package is in `submit/tops/`, built by
`python src/scripts/build_submission_package.py` after `paper\build.bat`. The
script stops if the manuscript and supplement exceed 30 pages together. The
earlier package for IEEE TIFS is still in `submit/`, and its form answers are in
`docs/archived/00_MANIFEST_tifs_20261013.md`. Working history is in
`docs/progress.md`.

Review is anonymous. **Only files outside `editor_only/` may go to reviewers.**

## Files for reviewers

| File | Upload as | Contents |
|---|---|---|
| `01_manuscript.pdf` | Main document | 23 pages, anonymous |
| `02_supplementary.pdf` | Supplementary material for review | 7 pages, anonymous |
| `main.zip` | Manuscript LaTeX source | 7 files, no author block, no comments |
| `supplementary.zip` | Supplement LaTeX source | 9 files, including `main.aux` |
| `figs.zip` | Figures, if the form asks | `fig_axes.png` |

## Files for the editors only (`editor_only/`)

| File | Upload as | Why it is not anonymous |
|---|---|---|
| `cover_letter.txt` | Cover letter | author names, both earlier decisions, both preprints |
| `03_prior_decisions.pdf` | Confidential file for the editor | names, and the title and arXiv number of the earlier version |
| `04_code.zip` | Only if an editor asks | public name of the mechanism, repository and host addresses |

If the form has no file type that is hidden from reviewers, do not upload
`03_prior_decisions.pdf`; offer it in the cover letter.

Checked 2026-12-30: both source archives, extracted into an empty directory,
compile to 23 and 7 anonymous pages with no undefined reference. Text, links and
metadata of the PDFs contain no author name, affiliation, deposit link, preprint
number, earlier manuscript number or mechanism name. The packaging script stops
if one appears in the LaTeX folders. All 906 registered claims verify; the R18
numbers are not in that registry.

## Before upload — authors

1. **Confirm the venue rules in a browser**; the ACM site refuses automated
   access. The 30-page total comes from an old page of the journal and has not
   been confirmed. Check also charges, whether a paper rejected by TOMM and TIFS
   may be submitted, and the policy on preprints under anonymous review.
2. **Update the IEEE DataPort deposit** (doi 10.21227/jnr0-jm15) with
   `src/exports/r18_panel/` and the rebuilt
   `paper/backup/supplementary_extended.pdf` (19 pages). The supplement points
   to that report for tables that were moved out of it, so the deposited copy is
   out of date until this is done.
3. **Update the Code Ocean capsule** to the code in `editor_only/04_code.zip`. As
   last recorded (September), its public v1.0 still contained this manuscript
   with the author names, so a search for the title could reveal them. Check
   this before submitting.
4. **All authors approve** the final PDFs and the cover letter.
