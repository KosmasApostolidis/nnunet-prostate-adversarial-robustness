"""Mean Delta-Dice of the first, central and last of the nine relative-position bins of Fig. 1
(FGSM, eps=0.1), with patient bootstrap 95% CIs (2,000 resamples, seed 42).

Slices are averaged within each patient and bin first, as in Fig. 1. Reads the per-fold CSVs under
results/camera_ready_assd/fgsm/ and writes <root>/analysis/end_bin_ci.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import slice_statistics_revision as rev  # noqa: E402

N_BINS = 9
N_BOOT = 2000
FOLDS = 5
BINS = {"base end": 0, "center": N_BINS // 2, "apex end": N_BINS - 1}


def load_model(model: str) -> pd.DataFrame:
    paths = sorted(
        (rev.ROOT / "fgsm").glob(
            f"{model}_fold[0-4]/{model}_fold[0-4]_per_slice_fgsm.csv"
        )
    )
    if len(paths) != FOLDS:
        raise SystemExit(
            f"{model}: expected {FOLDS} per-slice CSVs, found {len(paths)}"
        )
    frame = pd.concat(pd.read_csv(p) for p in paths)
    frame = frame[np.isclose(frame["epsilon"], 0.1) & (frame["gt_area"] > 0)]
    position = (frame["prostate_relative_position"] * N_BINS).astype(int)
    return frame.assign(bin=position.clip(upper=N_BINS - 1))


def main() -> None:
    rng = np.random.default_rng(rev.SEED)
    rows = []
    for model in ("wg", "zones"):
        for cls, g in load_model(model).groupby("class"):
            for label, index in BINS.items():
                means = (
                    g[g["bin"] == index]
                    .groupby("case_id")["dice_drop"]
                    .mean()
                    .to_numpy()
                )
                draws = means[rng.integers(0, len(means), (N_BOOT, len(means)))].mean(
                    axis=1
                )
                lo, hi = np.percentile(draws, [2.5, 97.5])
                rows.append(
                    {
                        "class": cls,
                        "bin": label,
                        "mean": means.mean(),
                        "lo": lo,
                        "hi": hi,
                        "n_patients": len(means),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(rev.OUT / "end_bin_ci.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
