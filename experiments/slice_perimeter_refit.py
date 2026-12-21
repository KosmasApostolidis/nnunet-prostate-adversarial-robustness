"""Reviewer 1 Q7: refit the primary model with a perimeter-to-area term.

Per-slice reference perimeter is measured on the preprocessed nnU-Net masks
(the grid the per-slice CSVs index), joined to the FGSM eps=0.1 slices, and the
patient fixed-effects model of slice_statistics_revision.py is refitted with
log(perimeter/area) added. Also reports the raw T2W intensity SD that sets the
z-score scale (Q5). Writes <root>/analysis/revision_perimeter_*.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import blosc2
import numpy as np
import pandas as pd
import pickle
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
from slice_statistics import load_slices  # noqa: E402
from slice_statistics_revision import OUT, ROOT, fe, groups  # noqa: E402

NN = REPO_ROOT / "nnUnet_paths"
DATASETS = {
    "wg": ("Dataset016_WgSegmentationPNetAndPicai", {"WG": 1}),
    "zones": (
        "Dataset019_ProstateZonesSegmentationWgFilteredLessDilated",
        {"TZ+CZ": 1, "PZ": 2},
    ),
}
PIXEL_MM = 0.5  # in-plane spacing of every preprocessed volume


def edge_perimeter(m: np.ndarray) -> int:
    """Count of pixel edges between the mask and background (always > 0)."""
    p = np.pad(m, 1)
    return int((p[1:] != p[:-1]).sum() + (p[:, 1:] != p[:, :-1]).sum())


def one_case(args: tuple[str, str]) -> tuple[list[dict], dict]:
    model, case = args
    ds, labels = DATASETS[model]
    pre = NN / "nnUNet_preprocessed" / ds / "nnUNetPlans_3d_fullres"
    seg = np.asarray(blosc2.open(str(pre / f"{case}_seg.b2nd"), mode="r")[:])[0]
    rows = []
    for cls, lab in labels.items():
        for z in range(seg.shape[0]):
            m = seg[z] == lab
            a = int(m.sum())
            if a:
                rows.append(
                    {
                        "class": cls,
                        "case_id": case,
                        "slice_idx": z,
                        "area_vox": a,
                        "perim_mm": edge_perimeter(m) * PIXEL_MM,
                    }
                )
    with open(pre / f"{case}.pkl", "rb") as fh:
        bbox = pickle.load(fh)["bbox_used_for_cropping"]
    img = sitk.GetArrayFromImage(
        sitk.ReadImage(str(NN / "nnUNet_raw" / ds / "imagesTr" / f"{case}_0000.nii.gz"))
    ).astype(np.float64)
    img = img[tuple(slice(lo, hi) for lo, hi in bbox)]
    gland = img[(seg > 0)[: img.shape[0], : img.shape[1], : img.shape[2]]]
    return rows, {
        "model": model,
        "case_id": case,
        "raw_sd": img.std(),
        "gland_mean": gland.mean(),
    }


def main() -> None:
    fg = load_slices(ROOT, "fgsm", 0.1)
    jobs = [
        ("wg" if c == "WG" else "zones", case)
        for c, case in fg.loc[fg["class"].isin(["WG", "PZ"]), ["class", "case_id"]]
        .drop_duplicates()
        .itertuples(index=False)
    ]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(one_case, jobs, chunksize=8))
    per = pd.DataFrame([r for rows, _ in res for r in rows])
    inten = pd.DataFrame([i for _, i in res])
    df = fg.merge(
        per, on=["class", "case_id", "slice_idx"], how="left", validate="one_to_one"
    )
    assert df["perim_mm"].notna().all(), "slices without a measured perimeter"
    assert (df["area_vox"] == df["gt_area"]).all(), (
        "preprocessed grid does not match CSV"
    )
    df["log_pa"] = np.log(df["perim_mm"] / df["area_mm2"])

    def pa(f: pd.DataFrame) -> dict:
        return {"log_pa": f["log_pa"].to_numpy()}

    rows = []
    for name, g in groups(df):
        for clean in ("linear", "spline"):
            rows.append(
                {
                    "analysis": "fe_fgsm_0.1_perimeter",
                    "group": name,
                    "clean": clean,
                    **fe(g, "dice_drop", clean, pa, terms=("base", "apex", "log_pa")),
                    "corr_logpa_logarea": np.corrcoef(
                        g["log_pa"], np.log(g["area_mm2"])
                    )[0, 1],
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "revision_perimeter_fe.csv", index=False)
    q = inten.groupby("model")[["raw_sd", "gland_mean"]].describe(
        percentiles=[0.25, 0.5, 0.75]
    )
    inten.to_csv(OUT / "revision_raw_intensity_sd.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    print(q.T.round(1).to_string())


if __name__ == "__main__":
    main()
