"""R18: three further attackers on the placement, direction and solved-map arms.

Implements the analysis registered in docs/Design.md before the run: seeds are
averaged within a query, intervals resample places, and Wilcoxon signed-rank
p-values are Holm-corrected over the nine placements within an attacker and
over the three new attackers for the direction and solved-map arms. The solved
map is scored on a noise field its optimiser never saw (the crossdraw rows).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "scripts"))
from analyze_placement_equivalence import holm  # noqa: E402
from make_placement_panel_table import ORDER  # noqa: E402

ATTACKERS = [("eigenplaces", "EigenPlaces"), ("dinov2salad", "DINOv2-SALAD"),
             ("dinov2_vitb14", "DINOv2 ViT-B/14")]
N_QUERIES, N_SEEDS = 400, 3


def read(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def hits(rows: List[dict], field: str, value: str, k: int = 1) -> Dict[str, float]:
    acc: Dict[str, Dict[str, float]] = {}
    for r in rows:
        if r[field] == value:
            by_seed = acc.setdefault(r["query_id"], {})
            if r["seed"] in by_seed:
                raise SystemExit(f"duplicate row {r['query_id']}/{value}/{r['seed']}")
            by_seed[r["seed"]] = float(int(r["correct_rank"]) <= k)
    if len(acc) != N_QUERIES or any(len(v) != N_SEEDS for v in acc.values()):
        raise SystemExit(f"{field}={value}: incomplete arm "
                         f"({len(acc)} queries); refusing to analyse a partial export")
    return {q: float(np.mean(list(v.values()))) for q, v in acc.items()}


def cluster_means(d: np.ndarray, groups: List[str], n: int, seed: int) -> np.ndarray:
    """Bootstrap means that resample whole places, from per-place totals."""
    _, inverse = np.unique(groups, return_inverse=True)
    total, size = np.bincount(inverse, weights=d), np.bincount(inverse)
    pick = np.random.default_rng(seed).integers(0, len(size), (n, len(size)))
    return total[pick].sum(axis=1) / size[pick].sum(axis=1)


def contrast(cond: Dict[str, float], ref: Dict[str, float], place_of) -> dict:
    qs = sorted(ref)
    d = np.array([cond[q] - ref[q] for q in qs])
    groups = [place_of[q] for q in qs]
    nz = d[d != 0]
    boots = cluster_means(d, groups, 10000, 1234)
    return {"top1": float(np.mean([cond[q] for q in qs])),
            "reference": float(np.mean([ref[q] for q in qs])),
            "delta": float(d.mean()),
            "ci": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "p": float(wilcoxon(nz).pvalue) if nz.size else 1.0,
            "p_tost": float(max(np.mean(boots >= 0.01), np.mean(boots <= -0.01))),
            "n_discordant": int(nz.size)}


def correct(cells: List[dict]) -> None:
    for c, p in zip(cells, holm([c["p"] for c in cells])):
        c["p_holm"] = p
        c["separates"] = p < 0.05 and (c["ci"][1] < 0 or c["ci"][0] > 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO / "src/exports/r18_panel")
    args = ap.parse_args()
    report = {"placement": {}, "direction": {}, "white_box": {}, "solved_map": {},
              "ranks": {}}
    for tag, _ in ATTACKERS:
        direction = read(args.root / f"dir_{tag}.csv")
        place_of = {r["query_id"]: r["correct_place"] for r in direction}
        iso = hits(direction, "condition", "isotropic")
        report["direction"][tag] = contrast(
            hits(direction, "condition", "transfer_3"), iso, place_of)
        report["white_box"][tag] = contrast(
            hits(direction, "condition", "white_box"), iso, place_of)
        report["ranks"][tag] = {
            c: [float(np.mean(list(hits(direction, "condition", c, k).values())))
                for k in (1, 5, 10)] for c in ("isotropic", "transfer_3")}
        solved = read(args.root / f"alloc_{tag}.csv")
        report["solved_map"][tag] = contrast(
            hits(solved, "condition", "opt_transfer_crossdraw"),
            hits(solved, "condition", "uniform_crossdraw"), place_of)
        rows: List[dict] = []
        for seed in (1234, 1235, 1236):
            rows += read(args.root / f"place_{tag}_s{seed}" / "per_query.csv")
        ref = hits(rows, "placement", "uniform")
        cells = [dict(placement=p, **contrast(hits(rows, "placement", p), ref, place_of))
                 for p in ORDER]
        correct(cells)
        report["placement"][tag] = cells
    # MixVPR: the published seven rules plus the two margin rules, the latter
    # paired against the uniform arm of their own run.
    old = read(REPO / "src/exports/placement_mixvpr_rows/per_query.csv")
    new = [r for seed in (1234, 1235, 1236)
           for r in read(args.root / f"margin_mixvpr_s{seed}" / "per_query.csv")]
    old_ref, new_ref = (hits(rows, "placement", "uniform") for rows in (old, new))
    print(f"MixVPR uniform: published {np.mean(list(old_ref.values())):.4f}, "
          f"rerun {np.mean(list(new_ref.values())):.4f}")
    cells = []
    for p in ORDER:
        rows, ref = (new, new_ref) if "margin" in p else (old, old_ref)
        cells.append(dict(placement=p, **contrast(hits(rows, "placement", p), ref,
                                                  place_of)))
    correct(cells)
    report["placement"]["mixvpr"] = cells
    for arm in ("direction", "white_box", "solved_map"):
        correct([report[arm][t] for t, _ in ATTACKERS])
    out = args.root / "summary.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")

    def show(name: str, c: dict) -> None:
        print(f"{name:34s} {c['reference']:.4f} -> {c['top1']:.4f} {c['delta']:+.4f} "
              f"[{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] holm={c['p_holm']:.2g} "
              f"tost={c['p_tost']:.3f}{'  SEPARATES' if c['separates'] else ''}")
    for tag, label in ATTACKERS:
        print(f"== {label}  ranks {report['ranks'][tag]}")
        for arm in ("direction", "white_box", "solved_map"):
            show(arm, report[arm][tag])
        for c in report["placement"][tag]:
            show("  " + c["placement"], c)
    print("== MixVPR")
    for c in report["placement"]["mixvpr"]:
        show("  " + c["placement"], c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
