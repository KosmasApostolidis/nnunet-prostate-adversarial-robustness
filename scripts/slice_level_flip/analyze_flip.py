"""Paired refits for the moved-padding FGSM run (eps = 0.1); the decision rule is in launch.sh.

Usage (repository root):
  python scripts/slice_level_flip/analyze_flip.py results/slice_level_flip/published \\
      results/slice_level_flip/pad-apex
Both trees hold the same patients. Each fit is the paper's patient fixed-effects model with a
patient-cluster bootstrap; the two trees share the bootstrap draws, so moved - baseline has a paired
CI. Outcomes: Delta-Dice with base x padded and apex x padded terms (all, padded and unpadded
volumes), and flipped voxels per mm of reference boundary (region only and adjusted).
Writes flip_analysis.csv into the moved tree, and table2_moved_padding.csv: the paper's adjusted model
on every volume of the moved tree, with linear clean Dice (the "Padding moved to the apex" row of
Table II) and with the clean-Dice spline (the "Moved padding and spline" row).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import slice_statistics_revision as rev  # noqa: E402

EXPECTED_SIDECARS = 10  # 2 models x 5 folds
KEY = ["fold", "case_id", "slice_idx", "class"]
MM_PER_PIXEL = 0.5  # in-plane spacing of both nnU-Net plans, as in slice_statistics.py


def interactions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    padded = rev.pad(frame) > 0
    region = frame["anatomical_region"]
    return {
        "base_x_padded": ((region == "Base") & padded).astype(float).to_numpy(),
        "apex_x_padded": ((region == "Apex") & padded).astype(float).to_numpy(),
    }


def region_only(
    frame: pd.DataFrame, clean: str, extra: dict | None = None
) -> pd.DataFrame:
    return rev.design(frame, clean, extra)[["base", "apex", *(extra or {})]]


def fe_draws(frame, outcome, clean, extra_fn=None, design=rev.design):
    """rev.fe on a frame sorted by patient, returning the point estimate and the draws."""
    frame = frame.sort_values(["case_id", "slice_idx"])
    X = design(frame, clean, extra_fn(frame) if extra_fn else None)
    pid = frame["case_id"]
    x = (X - X.groupby(pid).transform("mean")).to_numpy()
    y = (frame[outcome] - frame[outcome].groupby(pid).transform("mean")).to_numpy()
    codes, uniq = pd.factorize(pid)
    n, k = len(uniq), x.shape[1]
    xtx, xty = np.zeros((n, k, k)), np.zeros((n, k))
    np.add.at(xtx, codes, x[:, :, None] * x[:, None, :])
    np.add.at(xty, codes, x * y[:, None])
    point = np.linalg.lstsq(xtx.sum(0), xty.sum(0), rcond=None)[0]
    rng = np.random.default_rng(rev.SEED)
    draws = np.empty((rev.N_BOOT, k))
    for b in range(rev.N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        draws[b] = np.linalg.lstsq(np.tensordot(w, xtx, 1), w @ xty, rcond=None)[0]
    return list(X.columns), tuple(uniq), point, draws


def load(root: Path) -> pd.DataFrame:
    frame = rev.load_slices(root, "fgsm", 0.1)
    paths = sorted((root / "fgsm").glob("*_fold*/*_fold*_boundary_flips_fgsm.csv"))
    if len(paths) != EXPECTED_SIDECARS:
        raise SystemExit(f"{root}: expected 10 boundary sidecars, found {len(paths)}")
    side = pd.concat(pd.read_csv(p) for p in paths)
    side = side[np.isclose(side["epsilon"], 0.1)].drop(columns="epsilon")
    merged = frame.merge(side, on=KEY, how="left", validate="one_to_one")
    if merged["n_flipped"].isna().any():
        raise SystemExit(f"{root}: slices without a boundary-flips row")
    merged["flips_per_mm"] = merged["n_flipped"] / (
        merged["gt_perimeter_px"] * MM_PER_PIXEL
    )
    return merged


FITS = {  # name: (subset, outcome, clean term, extra terms, design)
    "dice_interaction": ("all", "dice_drop", "linear", interactions, rev.design),
    "dice_padded_only": ("padded", "dice_drop", "linear", None, rev.design),
    "dice_unpadded_only": ("unpadded", "dice_drop", "linear", None, rev.design),
    "boundary_region_only": ("all", "flips_per_mm", "none", None, region_only),
    "boundary_adjusted": ("all", "flips_per_mm", "linear", None, rev.design),
}
TERMS = ("base", "apex", "base_x_padded", "apex_x_padded")


def subset(g: pd.DataFrame, which: str) -> pd.DataFrame:
    padded = rev.pad(g) > 0
    return {"all": g, "padded": g[padded], "unpadded": g[~padded]}[which]


def rows_for(name, fit, base_g, moved_g, moved_label):
    which, outcome, clean, extra_fn, design = FITS[fit]
    cols, ids, p0, d0 = fe_draws(
        subset(base_g, which), outcome, clean, extra_fn, design
    )
    cols1, ids1, p1, d1 = fe_draws(
        subset(moved_g, which), outcome, clean, extra_fn, design
    )
    if ids != ids1 or cols != cols1:
        raise SystemExit(f"{name} {fit}: the two trees differ in patients or terms")
    out = []
    for t in (t for t in TERMS if t in cols):
        j = cols.index(t)
        for run, est, draws in (
            ("baseline", p0[j], d0[:, j]),
            (moved_label, p1[j], d1[:, j]),
            ("moved_minus_baseline", p1[j] - p0[j], d1[:, j] - d0[:, j]),
        ):
            lo, hi = np.percentile(draws, [2.5, 97.5])
            out.append(
                {
                    "group": name,
                    "fit": fit,
                    "term": t,
                    "run": run,
                    "estimate": est,
                    "lo": lo,
                    "hi": hi,
                    "n_patients": len(ids),
                }
            )
    return out


def check_against_paper(baseline: Path) -> None:
    """The re-run published arm must reproduce results/camera_ready_assd; report this first."""
    paper = rev.load_slices(rev.ROOT, "fgsm", 0.1)
    joined = rev.load_slices(baseline, "fgsm", 0.1).merge(
        paper, on=KEY, suffixes=("", "_paper")
    )
    diff = (joined["dice_drop"] - joined["dice_drop_paper"]).abs()
    print(
        f"re-run vs paper: {len(joined)}/{len(paper)} slices matched, "
        f"|d Delta-Dice| mean {diff.mean():.1e}, max {diff.max():.1e}"
    )


def main() -> None:
    baseline, moved = (Path(a).resolve() for a in sys.argv[1:3])
    check_against_paper(baseline)
    base_frame, moved_frame = load(baseline), load(moved)
    rows = []
    for (name, g0), (_, g1) in zip(
        rev.groups(base_frame)[:3], rev.groups(moved_frame)[:3]
    ):
        for fit in FITS:
            rows += rows_for(name, fit, g0, g1, moved.name)
    out = pd.DataFrame(rows)
    out.to_csv(moved / "flip_analysis.csv", index=False)
    print(out.round(3).to_string(index=False))
    table = pd.DataFrame(
        {"group": name, "clean": clean, **rev.fe(g, "dice_drop", clean)}
        for clean in ("linear", "spline")
        for name, g in rev.groups(rev.load_slices(moved, "fgsm", 0.1))[:3]
    )
    table.to_csv(moved / "table2_moved_padding.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
