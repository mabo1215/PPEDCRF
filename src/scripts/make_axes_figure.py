"""The paper's central contrast, on one axis.

A referee reading this paper has to assemble its main claim from a table of
placement deltas, a second table of direction contrasts and three paragraphs.
The claim is simpler than that: at one delivered distortion, every way of
allocating the budget lands on zero and pointing it somewhere does not. This
draws both families against the same Top-1 axis, with the intervals that decide
each verdict and the equivalence margin the protocol declared.

Left: every energy-matched placement against the uniform control, on both
attackers, with the place-clustered interval and the $\\pm0.01$ margin drawn.
Right: the directional contrasts against the isotropic control at the same
delivered distortion, on four held-out attackers.

Everything is recomputed from the released per-query rows; nothing is
transcribed.
"""
from __future__ import annotations

import argparse
import csv
import zlib
import glob
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def place_map(d6_dir: Path) -> dict:
    out = {}
    for path in sorted(glob.glob(str(d6_dir / "*.csv"))):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if "correct_place" not in (reader.fieldnames or []):
                continue
            for row in reader:
                out.setdefault(row["query_id"], row["correct_place"])
    return out


def per_query(path: str, key: str, backbone: str = "",
              sanitizer: str = "") -> dict:
    """key -> query -> Top-1, seeds averaged within a query.

    The transfer exports carry every attacker-side transform in the same file,
    so a contrast that does not filter on the sanitizer silently averages the
    untouched release together with twelve preprocessed ones and reports a
    third of the effect. That is what the first draft of this figure did.
    """
    arms = defaultdict(lambda: defaultdict(list))
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if backbone and r.get("backbone", backbone) != backbone:
                continue
            if sanitizer and r.get("sanitizer", sanitizer) != sanitizer:
                continue
            arms[r[key]][r["query_id"]].append(int(r["correct_rank"]) == 1)
    return {k: {q: float(np.mean(v)) for q, v in d.items()}
            for k, d in arms.items()}


def contrast(arm: dict, ref: dict, places: dict, seed: int, n_boot: int):
    qs = sorted(set(arm) & set(ref) & set(places))
    d = np.array([arm[q] - ref[q] for q in qs])
    ids = np.array([places[q] for q in qs])
    uniq, inv = np.unique(ids, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        draws[b] = d[np.concatenate([groups[i] for i in pick])].mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


PLACEMENT_LABEL = {"learned": "learned support", "oracle_grad": "score-gradient",
                   "anti_oracle_grad": "anti-score-grad.", "saliency": "saliency",
                   "center": "centre bias", "random_fixed": "fixed random",
                   "edge": "edge magnitude"}


# A solved map is still a placement, so it is labelled as one; what separates
# the two entries is only what the optimiser was allowed to see.
OPTIMISED_LABEL = {
    "opt_transfer": "solved, surrogates",
    "opt_whitebox": "solved, attacker",
}


R18 = [("EigenPlaces", "eigenplaces"), ("DINOv2-SALAD", "dinov2salad"),
       ("DINOv2 ViT-B/14", "dinov2_vitb14")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exports", default=str(REPO / "src" / "exports"))
    ap.add_argument("--out", default=str(REPO / "paper" / "figs" / "fig_axes.png"))
    ap.add_argument("--n_boot", type=int, default=4000)
    args = ap.parse_args()
    ex = Path(args.exports)
    places = place_map(ex / "tifs_d6")

    rows = []
    # Five attackers, not two. The prescribed rules were extended to
    # Patch-NetVLAD, the ViT and CLIP after the fourteenth review pointed out
    # that the two attackers a solved map separates on were exactly the two no
    # prescribed rule had faced; on Patch-NetVLAD four of nine separate, which
    # is why this panel can no longer be drawn from ResNet18 and MixVPR alone.
    for label, path, backbone in [
            ("ResNet18", str(ex / "icme2027_placement_msls/final/per_query.csv"),
             "resnet18"),
            ("MixVPR", str(ex / "placement_mixvpr_rows/per_query.csv"), ""),
            ("Patch-NetVLAD", str(ex / "placement_panel/merged_pnv.csv"), ""),
            ("ViT-B/16", str(ex / "placement_panel/merged_vit.csv"), ""),
            ("CLIP ViT-L/14", str(ex / "placement_panel/merged_clip.csv"), "")]:
        if not Path(path).exists():
            continue
        arms = per_query(path, "placement", backbone)
        ref = arms["uniform"]
        for name in ["learned", "anti_oracle_grad", "oracle_grad", "saliency",
                     "center", "random_fixed", "edge"]:
            if name not in arms:
                continue
            d, lo, hi = contrast(arms[name], ref, places,
                                 zlib.crc32(name.encode()) % 9999,
                                 args.n_boot)
            rows.append((f"{PLACEMENT_LABEL[name]} ({label})", d, lo, hi))

    # R18: three newer attackers, one export file per seed.
    r18 = ex / "r18_panel"
    for label, tag in R18:
        arms = {}
        for path in sorted(r18.glob(f"place_{tag}_s*/per_query.csv")):
            for name, val in per_query(str(path), "placement", "").items():
                for q, v in val.items():
                    arms.setdefault(name, {}).setdefault(q, []).append(v)
        arms = {n: {q: float(np.mean(v)) for q, v in qs.items()}
                for n, qs in arms.items()}
        for name in ["learned", "anti_oracle_grad", "oracle_grad", "saliency",
                     "center", "random_fixed", "edge"]:
            if name in arms:
                d, lo, hi = contrast(arms[name], arms["uniform"], places,
                                     zlib.crc32(name.encode()) % 9999, args.n_boot)
                rows.append((f"{PLACEMENT_LABEL[name]} ({label})", d, lo, hi))

    # The solved maps go on the same panel as the prescribed ones, because the
    # whole point of the comparison is that they are the same axis given a
    # different amount of search. Absent trees are skipped so the figure can be
    # regenerated on a checkout that does not carry the run.
    #
    # Both arms are the "crossdraw" ones: a map solved against the exact noise
    # realisation it will be released with is choosing signs, not places, and
    # the manuscript is explicit that such a map must be scored on a field the
    # optimiser never saw. Pairing a crossdraw arm against the same-field
    # uniform arm reintroduces the confound from the other side, so the
    # reference is the crossdraw uniform too. Drawing the same-field pairing
    # here -- which an earlier version of this script did -- put an interval
    # excluding zero on the surrogate-solved ResNet18 row and contradicted the
    # text beside the figure.
    # Four of these five share one map: solved against {ResNet50, VGG16,
    # CosPlace}, which contains none of them, so the released frames are the
    # same object and only the reader changes. MixVPR's arm is a second map --
    # it is the evaluation target there, so ResNet18 joins its ensemble. The
    # objective trace and the top-decile share are the check: 2.841 -> 2.465
    # and 0.547 in all four.
    alloc_dir = ex / "optimised_allocation"
    for label, stem, cond in [
            ("ResNet18", "r1_r18_exp", "opt_transfer"),
            ("ResNet18", "r1_r18_exp", "opt_whitebox"),
            ("MixVPR", "r1_mix_exp", "opt_transfer"),
            ("MixVPR", "r1_mix_exp", "opt_whitebox"),
            ("Patch-NetVLAD", "r13_pnv_exp", "opt_transfer"),
            ("ViT-B/16", "r13_vit_exp", "opt_transfer"),
            ("CLIP ViT-L/14", "r10_clip_alloc", "opt_transfer"),
            ("CLIP ViT-L/14", "r10_clip_alloc", "opt_whitebox"),
            *[(label, f"r18:alloc_{tag}", "opt_transfer") for label, tag in R18]]:
        if stem.startswith("r18:"):
            paths = sorted(r18.glob(f"{stem[4:]}.csv"))
        elif stem.startswith("r10_"):
            paths = sorted((ex / "r10_clip").glob(f"{stem}.csv"))
        else:
            paths = sorted(alloc_dir.glob(f"{stem}*.csv"))
        if not paths:
            continue
        arms = {}
        for path in paths:
            for key, val in per_query(str(path), "condition").items():
                arms.setdefault(key, {}).update(val)
        arm_key, ref_key = f"{cond}_crossdraw", "uniform_crossdraw"
        if arm_key not in arms or ref_key not in arms:
            continue
        d, lo, hi = contrast(arms[arm_key], arms[ref_key], places,
                             zlib.crc32(f"{stem}{cond}".encode()) % 9999,
                             args.n_boot)
        rows.append((f"{OPTIMISED_LABEL[cond]} ({label})", d, lo, hi))

    direction = []
    for label, path, cond in [
            ("ResNet18, 3 surrogates", ex / "tifs_d6" / "d6_r18_plain.csv",
             "transfer_3"),
            ("Patch-NetVLAD, 3", ex / "tifs_a7b" / "a7b_pnv_plain.csv",
             "transfer_3"),
            ("MixVPR, 4 surrogates", ex / "tifs_d6" / "d6_mix_plain.csv",
             "transfer_4"),
            ("ViT-B/16, 3 (no shared trunk)", ex / "tifs6_vit" / "vit_plain.csv",
             "transfer_3"),
            ("CLIP ViT-L/14, 3", ex / "r10_clip" / "r10_clip_dir.csv",
             "transfer_3"),
            *[(label, r18 / f"dir_{tag}.csv", "transfer_3") for label, tag in R18]]:
        if not Path(path).is_file():
            print(f"[skip ] {label}: {path} absent")
            continue
        arms = per_query(str(path), "condition", sanitizer="none")
        if cond not in arms or "isotropic" not in arms:
            print(f"[skip ] {label}: conditions {sorted(arms)}")
            continue
        d, lo, hi = contrast(arms[cond], arms["isotropic"], places,
                             len(label), args.n_boot)
        direction.append((label, d, lo, hi))

    # The full text width of the single-column ACM page. Each placement rule
    # carries every attacker on one row, offset vertically.
    # Equal widths and one shared x-range. The figure exists to put the two
    # axes on the same scale, and two panels at different scales would invite
    # exactly the comparison error it is meant to prevent.
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.9), sharex=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    ax.axvspan(-0.01, 0.01, color="0.88", zorder=0)
    ax.axvline(0, color="0.4", lw=0.7, zorder=1)
    # The prescribed rules first, then the two solved maps. Keeping them on one
    # axis is the point: every rule anyone has proposed sits inside the margin,
    # and the map found by solving the same objective does not.
    names = [PLACEMENT_LABEL[k] for k in
             ["learned", "anti_oracle_grad", "oracle_grad", "saliency",
              "center", "random_fixed", "edge"]]
    names += [OPTIMISED_LABEL["opt_transfer"], OPTIMISED_LABEL["opt_whitebox"]]
    by_rule = {n: [] for n in names}
    for label, d, lo, hi in rows:
        rule, attacker = label.rsplit(" (", 1)
        by_rule.setdefault(rule, []).append((attacker.rstrip(")"), d, lo, hi))
    # Three attackers now appear on the solved rows and two on the prescribed
    # ones, so the vertical offsets are spread over however many a row carries
    # rather than over a fixed pair.
    STYLE = {"ResNet18": ("#2a6099", "o"),
             "MixVPR": ("#b03030", "s"),
             "Patch-NetVLAD": ("#c07000", "D"),
             "ViT-B/16": ("#6a4ca0", "v"),
             "CLIP ViT-L/14": ("#1b7f5a", "^"),
             "EigenPlaces": ("#111111", "P"),
             "DINOv2-SALAD": ("#d0508a", "X"),
             "DINOv2 ViT-B/14": ("#4aa3a3", "<")}
    for y, rule in enumerate(names):
        entries = by_rule.get(rule, [])
        if not entries:
            continue
        span = 0.105 * (len(entries) - 1) if len(entries) > 1 else 0.0
        offs = np.linspace(-span / 2, span / 2, len(entries)) if span else [0.0]
        for (attacker, d, lo, hi), off in zip(entries, offs):
            colour, marker = STYLE.get(attacker, ("#555555", "D"))
            ax.plot([lo, hi], [y + off, y + off], color=colour, lw=0.9, zorder=2)
            ax.plot([d], [y + off], marker, ms=2.6, color=colour, zorder=3)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel(r"$\Delta$ Top-1 vs uniform", fontsize=7.5)
    ax.set_title("Allocation", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    # Wide enough for the strongest contrast on either panel. The prescribed
    # rules collapsing into the shaded margin at this scale is the finding,
    # not a legibility problem.
    ax.set_xlim(-0.235, 0.035)
    ax.set_xticks([-0.20, -0.10, 0.0])
    handles = [plt.Line2D([], [], color=c, marker=m, ms=4, lw=0.9, label=n)
               for n, (c, m) in STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.8,
               frameon=False, bbox_to_anchor=(0.5, -0.09))

    ax = axes[1]
    ax.axvspan(-0.01, 0.01, color="0.88", zorder=0)
    ax.axvline(0, color="0.4", lw=0.7, zorder=1)
    short = {"ResNet18, 3 surrogates": "ResNet18",
             "Patch-NetVLAD, 3": "Patch-NetVLAD",
             "MixVPR, 4 surrogates": "MixVPR",
             "ViT-B/16, 3 (no shared trunk)": "ViT-B/16$^{*}$",
             "CLIP ViT-L/14, 3": "CLIP ViT-L/14$^{*}$",
             "DINOv2-SALAD": "DINOv2-SALAD$^{*}$",
             "DINOv2 ViT-B/14": "DINOv2 ViT-B/14$^{*}$"}
    ys = np.arange(len(direction))
    for y, (label, d, lo, hi) in zip(ys, direction):
        ax.plot([lo, hi], [y, y], color="#2a6099", lw=1.0, zorder=2)
        ax.plot([d], [y], "o", ms=3.0, color="#2a6099", zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([short.get(r[0], r[0]) for r in direction], fontsize=7)
    ax.set_ylim(len(direction) - 0.5, -0.5)
    ax.set_xlabel(r"$\Delta$ Top-1 vs isotropic", fontsize=7.5)
    ax.set_title("Direction", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    # sharex already fixes the range; setting it again here would silently
    # move the left panel too.
    ax.set_xticks([-0.20, -0.10, 0.0])

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # The two panels differ in scale by a factor of four; the caption says so,
    # and the shared margin band is drawn on both so the reader can see it.
    fig.tight_layout(pad=0.35, w_pad=0.9)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 600 dpi: this is a 5.5in panel carrying 6.8pt labels, and the
    # submission is raster-only, so the density has to carry the smallest
    # glyph rather than the figure's nominal size.
    fig.savefig(out, bbox_inches="tight", dpi=600)
    _flatten_png(out)
    print(f"[figure] {out}")

    # A figure's numbers should be checkable like a table's. This sidecar
    # carries every plotted point and interval in the form the claim auditor
    # locates, so what the figure shows is verified against the released rows
    # rather than trusted because it was drawn by a script.
    side = out.with_suffix("").with_name("fig_axes_values") .with_suffix(".tex")
    side = Path(str(REPO / "paper" / "generated" / "fig_axes_values.tex"))
    lines = ["% Generated by src/scripts/make_axes_figure.py. Not typeset:",
             "% the values plotted in the two-axis figure, so the claim",
             "% auditor can verify a figure the way it verifies a table.",
             "\\begin{comment}"]
    for name, d, lo, hi in rows + direction:
        lines.append(f"% {name}: ${d:+.4f}$ $[{lo:+.3f},{hi:+.3f}]$")
    lines.append("\\end{comment}")
    side.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[values] {side}")
    for name, d, lo, hi in rows + direction:
        print(f"[data ] {name:34s} {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    return 0



def _flatten_png(path) -> None:
    """Write the PNG back as opaque RGB on white.

    Matplotlib writes RGBA whatever the figure's facecolor, and an alpha
    channel is something print pipelines are entitled to handle differently
    from each other. Nothing in these figures is transparent, so the channel
    carries no information and is dropped here rather than left to a converter.
    """
    p = str(path)
    if not p.lower().endswith(".png"):
        return
    from PIL import Image
    im = Image.open(p)
    if im.mode != "RGBA":
        return
    flat = Image.new("RGB", im.size, (255, 255, 255))
    flat.paste(im, mask=im.split()[3])
    flat.save(p)

if __name__ == "__main__":
    raise SystemExit(main())
