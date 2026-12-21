"""Pooled and within-patient Spearman rho between foreground area and Delta-Dice
for the slice-level paper (FGSM, eps=0.1).

For the within-patient rho, log area and Delta-Dice are centred on each patient's
mean before ranking, so only within-patient variation remains. CIs are the paper's
patient-cluster bootstrap (_cluster_bootstrap_spearman: 1,000 resamples, seed 42).
Writes <root>/analysis/within_patient_spearman.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "src"))
import slice_statistics_revision as rev  # noqa: E402
from mri_prostate_seg.experiments.slice_vulnerability.figures import (  # noqa: E402
    _cluster_bootstrap_spearman,
)


def main() -> None:
    fg = rev.load_slices(rev.ROOT, "fgsm", 0.1)
    rows = []
    for cls in ("WG", "TZ+CZ", "PZ"):
        g = fg[fg["class"] == cls]
        pid = g["case_id"].astype(str)
        log_area = np.log(g["area_mm2"])
        x = (log_area - log_area.groupby(pid).transform("mean")).to_numpy()
        y = (g["dice_drop"] - g["dice_drop"].groupby(pid).transform("mean")).to_numpy()
        keys = list(zip(g["fold"].astype(int), pid))
        rho, _, lo, hi, n = _cluster_bootstrap_spearman(x, y, keys)
        pooled, _, plo, phi, _ = _cluster_bootstrap_spearman(
            g["area_mm2"].to_numpy(), g["dice_drop"].to_numpy(), keys
        )
        rows.append(
            {
                "class": cls,
                "within_rho": rho,
                "within_lo": lo,
                "within_hi": hi,
                "pooled_rho": pooled,
                "pooled_lo": plo,
                "pooled_hi": phi,
                "n_patients": n,
                "n_slices": len(g),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(rev.OUT / "within_patient_spearman.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
