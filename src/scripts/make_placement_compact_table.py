"""Every prescribed placement rule against all eight attackers, in one table.

One row per rule and one column per attacker, in two blocks of four so the
intervals stay readable at the width of an ACM page. ResNet18 is parsed from
its generated table and Patch-NetVLAD, ViT-B/16 and CLIP from the panel table,
so those columns cannot disagree with them. MixVPR and the three R18 attackers
come from src/exports/r18_panel/summary.json (analyze_r18_panel.py). All
intervals are place-clustered. Regenerate those sources first, then this.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / "paper" / "generated"

# Row order and the one spelling the compact table prints. The three source
# tables abbreviate the inverse score-gradient rule differently.
RULES = [
    ("learned support", ("learned support",)),
    ("score-gradient", ("score-gradient",)),
    ("anti-score-grad.", ("anti-score-grad.", "anti-score-gradient")),
    ("saliency", ("saliency",)),
    ("centre bias", ("centre bias",)),
    ("fixed random", ("fixed random",)),
    ("edge magnitude", ("edge magnitude",)),
    ("margin gradient", ("margin gradient",)),
    ("anti-margin grad.", ("anti-margin grad.",)),
]
BLOCKS = [["ResNet18", "MixVPR", "Patch-NetVLAD", "ViT-B/16"],
          ["CLIP ViT-L/14", "EigenPlaces", "DINOv2-SALAD", "DINOv2 ViT-B/14"]]
ATTACKERS = [a for block in BLOCKS for a in block]
SUMMARY = REPO / "src" / "exports" / "r18_panel" / "summary.json"
KEYS = dict(zip(["learned", "oracle_grad", "anti_oracle_grad", "saliency",
                 "center", "random_fixed", "edge", "margin_oracle",
                 "anti_margin_oracle"], [name for name, _ in RULES]))

NUM = r"[+-]?\d+\.\d+"
CI = re.compile(rf"\[\s*({NUM})\s*,\s*({NUM})\s*\]")


def _cells(line: str) -> List[str]:
    return [c.strip() for c in line.rstrip().rstrip("\\").split("&")]


def _delta(cell: str) -> float:
    return float(cell.strip("$ "))


def _ci(cell: str) -> Tuple[float, float]:
    m = CI.search(cell.replace("$", ""))
    if not m:
        raise SystemExit(f"no interval in cell {cell!r}")
    return float(m.group(1)), float(m.group(2))


Cell = Dict[str, object]


def parse_single(path: Path, ci_column: int) -> Tuple[float, Dict[str, Cell]]:
    """One attacker's table: the uniform reference and one cell per rule."""
    ref, cells = None, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or not line.rstrip().endswith("\\\\"):
            continue
        c = _cells(line)
        name = c[0].replace(r"\quad", "").strip()
        if name.startswith("uniform"):
            ref = float(c[1])
            continue
        if name == "Placement":
            continue
        cells[name] = {"delta": _delta(c[2]), "ci": _ci(c[ci_column]),
                       "verdict": c[-1]}
    if ref is None:
        raise SystemExit(f"no uniform reference in {path}")
    return ref, cells


def parse_panel(path: Path) -> Dict[str, Tuple[float, Dict[str, Cell]]]:
    """The three-attacker panel: one block per attacker."""
    head = re.compile(r"\\textit\{([^}]*)\}\s*\(uniform reference\s*(" + NUM + r")")
    out: Dict[str, Tuple[float, Dict[str, Cell]]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = head.search(line)
        if m:
            current = m.group(1)
            out[current] = (float(m.group(2)), {})
            continue
        if current is None or "&" not in line or line.lstrip().startswith("Placement"):
            continue
        c = _cells(line)
        name = c[0].replace(r"\quad", "").strip()
        out[current][1][name] = {"delta": _delta(c[2]), "ci": _ci(c[3]),
                                 "verdict": c[-1]}
    return out


def from_summary(cells: List[dict]) -> Tuple[float, Dict[str, Cell]]:
    out = {}
    for c in cells:
        verdict = ("separates" if c["separates"] else
                   "negligible" if max(map(abs, c["ci"])) <= 0.01 else "none det.")
        out[KEYS[c["placement"]]] = {"delta": c["delta"], "ci": tuple(c["ci"]),
                                     "verdict": verdict}
    return cells[0]["reference"], out


def fmt(cell: Cell) -> str:
    lo, hi = cell["ci"]
    # The interval is set in math mode so its signs print as minus signs
    # rather than hyphens.
    body = (rf"${cell['delta']:+.4f}$ "
            rf"{{\tiny$[{lo:+.3f},{hi:+.3f}]$}}")
    if cell["verdict"] == "separates":
        return rf"{{\bfseries\boldmath {body}}}"
    if cell["verdict"] == "negligible":
        return body + r"$^{\dagger}$"
    return body


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(GEN / "tab_placement_compact.tex"))
    args = ap.parse_args()

    # The weak-attacker table prints both units; the place-clustered interval
    # (fifth column) is the one the panel prints, so that is the one kept.
    r18 = parse_single(GEN / "tab_placement_msls.tex", ci_column=4)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))["placement"]
    panel = parse_panel(GEN / "tab_placement_panel.tex")
    source = {"ResNet18": r18, **panel,
              "MixVPR": from_summary(summary["mixvpr"]),
              "EigenPlaces": from_summary(summary["eigenplaces"]),
              "DINOv2-SALAD": from_summary(summary["dinov2salad"]),
              "DINOv2 ViT-B/14": from_summary(summary["dinov2_vitb14"])}
    missing = [a for a in ATTACKERS if a not in source]
    if missing:
        raise SystemExit(f"attackers missing from the source tables: {missing}")

    body = []
    for block in BLOCKS:
        body += ["Placement & " + " & ".join(block) + r" \\", r"\hline",
                 "uniform (Top-1)" + "".join(
                     f" & {source[a][0]:.4f}" for a in block) + r" \\"]
        for label, aliases in RULES:
            row = [label]
            for a in block:
                row.append(fmt(next(source[a][1][n] for n in aliases
                                    if n in source[a][1])))
            body.append(" & ".join(row) + r" \\")
        body.append(r"\hline")

    caption = (
        r"Every prescribed placement rule against all eight attackers: 400 "
        r"queries, three seeds averaged within a query, equal delivered "
        r"distortion. Each cell is $\Delta$ Top-1 against that attacker's own "
        r"uniform reference with its place-clustered 95\% interval. Negative "
        r"means better privacy. \textbf{Bold}: the interval excludes zero and "
        r"the contrast survives Holm correction over the nine rules. "
        r"$\dagger$: the whole interval lies inside the $\pm0.01$ margin "
        r"declared in advance. The learned row is the released map, which is "
        r"constant and so equals the uniform control.")
    lines = [
        "% Generated by src/scripts/make_placement_compact_table.py from the",
        "% placement tables and the R18 summary. Do not edit by hand.",
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:placement_compact}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(BLOCKS[0]) + "}", r"\hline",
        *body,
        r"\end{tabular}%", r"}", r"\end{table}",
    ]
    out = Path(args.out)
    # newline="\n": the platform separator would otherwise rewrite every line
    # of a committed LF table when regenerated on Windows. open() rather than
    # write_text(), whose newline argument needs Python 3.10.
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
