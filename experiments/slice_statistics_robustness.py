"""Robustness refits for the EMBC 2027 slice-level manuscript (Sensitivity, Results).

Adds to slice_statistics_revision.py:
(a) FGSM eps=0.1 base/apex effects per fold, without border-touching glands
    (reference foreground on the first or last slice) and with other region cuts;
(b) PGD / Auto-PGD fixed-effects estimates at eps=0.04 and 0.06;
(c) the WG base x padded and region x label-source terms in one model;
(d) the share of slices with an empty FGSM prediction, all and newly emptied;
(e) the FGSM refit without slices with zero clean Dice;
(f) the PZ equal-damage comparison (FGSM eps=0.02 vs Noise eps=0.1, Base-Mid gap).
Writes <root>/analysis/revision_robustness.csv, revision_empty_predictions.csv
and revision_equal_damage.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
from slice_statistics import load_slices  # noqa: E402
from slice_statistics_revision import OUT, ROOT, fe, groups, pad  # noqa: E402

CLEAN_TERMS = ("linear", "spline")
REGION_CUTS = ((0.25, 0.75), (0.2, 0.8), (0.3, 0.7))


def recut(frame: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    r = frame["prostate_relative_position"]
    region = np.where(r < lo, "Base", np.where(r >= hi, "Apex", "Mid"))
    return frame.assign(anatomical_region=region)


def touches_border(frame: pd.DataFrame) -> pd.Series:
    return (frame["first_prostate_slice"] <= 0) | (
        frame["last_prostate_slice"] >= frame["total_slices"] - 1
    )


def label_and_padding(g: pd.DataFrame) -> dict[str, np.ndarray]:
    base = g["anatomical_region"] == "Base"
    apex = g["anatomical_region"] == "Apex"
    manual = g["source"] == "in-house"
    return {
        "base_x_padded": (base & (pad(g) > 0)).astype(float).to_numpy(),
        "base_x_manual": (base & manual).astype(float).to_numpy(),
        "apex_x_manual": (apex & manual).astype(float).to_numpy(),
    }


def row(analysis: str, group: str, clean: str, res: dict) -> dict:
    return {"analysis": analysis, "group": group, "clean": clean, **res}


def fgsm_refits(rows: list[dict]) -> None:
    fg = load_slices(ROOT, "fgsm", 0.1)
    for name, g in groups(fg)[:3]:
        for clean in CLEAN_TERMS:
            for f in sorted(g["fold"].unique()):
                rows.append(
                    row(
                        f"fold{f}",
                        name,
                        clean,
                        fe(g[g["fold"] == f], "dice_drop", clean),
                    )
                )
            rows.append(
                row(
                    "no_border",
                    name,
                    clean,
                    fe(g[~touches_border(g)], "dice_drop", clean),
                )
            )
            for lo, hi in REGION_CUTS:
                rows.append(
                    row(
                        f"cuts_{lo}_{hi}",
                        name,
                        clean,
                        fe(recut(g, lo, hi), "dice_drop", clean),
                    )
                )
            rows.append(
                row(
                    "no_zero_clean",
                    name,
                    clean,
                    fe(g[g["dice_clean"] > 0], "dice_drop", clean),
                )
            )
    wg = fg[fg["class"] == "WG"]
    terms = ("base", "base_x_padded", "base_x_manual", "apex_x_manual")
    for clean in CLEAN_TERMS:
        res = fe(wg, "dice_drop", clean, label_and_padding, terms=terms)
        rows.append(row("fe_wg_label_padding_joint", "WG", clean, res))


def iterative_refits(rows: list[dict]) -> None:
    for arm in ("pgd", "auto_pgd"):
        for eps in (0.04, 0.06):
            f = load_slices(ROOT, arm, eps)
            for name, g in groups(f)[:3]:
                for clean in CLEAN_TERMS:
                    rows.append(
                        row(f"fe_{arm}_{eps}", name, clean, fe(g, "dice_drop", clean))
                    )


def empty_predictions() -> pd.DataFrame:
    cols = ["class", "epsilon", "anatomical_region", "asd_adv", "asd_clean"]
    files = sorted(ROOT.glob("fgsm/*_fold*/*_per_slice_fgsm.csv"))
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in files])
    d = d[np.isclose(d["epsilon"], 0.1)]
    d = d.assign(
        empty=d["asd_adv"].isna(),
        newly_empty=d["asd_adv"].isna() & d["asd_clean"].notna(),
    )
    return (
        d.groupby(["class", "anatomical_region"])
        .agg(
            n_slices=("empty", "size"),
            empty_share=("empty", "mean"),
            newly_empty_share=("newly_empty", "mean"),
        )
        .reset_index()
    )


def pz_base_mid_gap(frame: pd.DataFrame) -> pd.Series:
    pz = frame[frame["class"] == "PZ"]
    p = pz.groupby(["case_id", "anatomical_region"])["dice_drop"].mean().unstack()
    return (p["Base"] - p["Mid"]).dropna()


def equal_damage(n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    fgsm = load_slices(ROOT, "fgsm", 0.02)
    noise = load_slices(ROOT, "noise", 0.1)
    ga, gb = pz_base_mid_gap(fgsm), pz_base_mid_gap(noise)
    idx = ga.index.intersection(gb.index)
    diff = (ga[idx] - gb[idx]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(n_boot)]

    def mid(f: pd.DataFrame) -> float:
        pz_mid = f[(f["class"] == "PZ") & (f["anatomical_region"] == "Mid")]
        return pz_mid.groupby("case_id")["dice_drop"].mean().mean()

    return pd.DataFrame(
        [
            {
                "comparison": "PZ Base-Mid gap, FGSM eps=0.02 minus Noise eps=0.1",
                "mid_dice_drop_fgsm": mid(fgsm),
                "mid_dice_drop_noise": mid(noise),
                "difference": diff.mean(),
                "ci95_low": np.percentile(boots, 2.5),
                "ci95_high": np.percentile(boots, 97.5),
                "n_patients": len(diff),
                "n_boot": n_boot,
            }
        ]
    )


def main() -> None:
    rows: list[dict] = []
    fgsm_refits(rows)
    iterative_refits(rows)
    pd.DataFrame(rows).to_csv(OUT / "revision_robustness.csv", index=False)
    empty_predictions().to_csv(OUT / "revision_empty_predictions.csv", index=False)
    equal_damage().to_csv(OUT / "revision_equal_damage.csv", index=False)


if __name__ == "__main__":
    main()
