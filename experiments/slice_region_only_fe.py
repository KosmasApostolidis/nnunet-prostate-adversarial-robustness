"""Region-only patient fixed-effects model for the slice-level paper (FGSM, eps=0.1).

Fits the patient fixed-effects model of slice_statistics_revision.py with only the
base/apex indicators (no area or clean-Dice terms), next to its area-only and
area + linear clean-Dice fits. Run slice_statistics_revision.py first: the last two
fits are checked against its revision_fe.csv. Writes <root>/analysis/region_only_fe.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import slice_statistics_revision as rev  # noqa: E402


def region_only(
    frame: pd.DataFrame, clean: str, extra: dict | None = None
) -> pd.DataFrame:
    """Base/apex indicators only; stands in for rev.design in the region-only fit."""
    return pd.DataFrame(
        {
            "base": (frame["anatomical_region"] == "Base").astype(float).to_numpy(),
            "apex": (frame["anatomical_region"] == "Apex").astype(float).to_numpy(),
        },
        index=frame.index,
    )


def main() -> None:
    fg = rev.load_slices(rev.ROOT, "fgsm", 0.1)
    full_design = rev.design
    rows = []
    for name, g in rev.groups(fg)[:3]:
        rev.design = region_only  # fe() looks design up at call time
        try:
            fit = rev.fe(g, "dice_drop", "none")
        finally:
            rev.design = full_design
        rows.append({"group": name, "model": "region_only", **fit})
        rows.append(
            {"group": name, "model": "area_only", **rev.fe(g, "dice_drop", "none")}
        )
        rows.append(
            {
                "group": name,
                "model": "area_clean_linear",
                **rev.fe(g, "dice_drop", "linear"),
            }
        )
    out = pd.DataFrame(rows)
    ref = pd.read_csv(rev.OUT / "revision_fe.csv")
    ref = ref[ref["analysis"] == "fe_fgsm_0.1"]
    for _, r in out[out["model"] != "region_only"].iterrows():
        clean = "none" if r["model"] == "area_only" else "linear"
        m = ref[(ref["group"] == r["group"]) & (ref["clean"] == clean)].iloc[0]
        if abs(m["base"] - r["base"]) > 1e-9 or abs(m["apex"] - r["apex"]) > 1e-9:
            raise SystemExit(f"{r['group']} {r['model']}: differs from revision_fe.csv")
    out.to_csv(rev.OUT / "region_only_fe.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
