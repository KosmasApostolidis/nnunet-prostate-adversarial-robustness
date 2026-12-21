"""Re-analyses for the EMBC 2027 revision of the slice-level manuscript.

Reuses the per-slice CSVs read by slice_statistics.py and adds:
(a) the linear and spline clean-Dice fixed-effects models and an area-only model;
(b) clean-Dice overlap by region and a common-support refit;
(c) the region x label-source interaction for the WG;
(d) PGD / Auto-PGD fixed-effects estimates at the smallest budget;
(e) PZ mid-gland damage of the FGSM eps=0.02 and Noise eps=0.1 arms;
(f) slice-axis padding per case and the base effect by padding;
(g) the FGSM - Noise excess under both clean-Dice terms;
(h) coarsened within-patient matching on area quartile and clean-Dice bin.
Writes <root>/analysis/revision_*.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))
from slice_statistics import N_BOOT, SEED, load_slices  # noqa: E402

ROOT = REPO_ROOT / "results" / "camera_ready_assd"
OUT = ROOT / "analysis"
Z_STRIDE = (
    4  # product of the slice-axis pooling strides (3d_fullres plans, D016 and D019)
)


def design(frame, clean, extra=None):
    """Base/apex indicators, cubic log area and a clean-Dice term (none, linear, spline)."""
    la = np.log(frame["area_mm2"].to_numpy())
    d = {
        "base": (frame["anatomical_region"] == "Base").astype(float).to_numpy(),
        "apex": (frame["anatomical_region"] == "Apex").astype(float).to_numpy(),
        "la": la,
        "la2": la**2,
        "la3": la**3,
    }
    if clean == "linear":
        d["clean"] = frame["dice_clean"].to_numpy()
    elif clean == "spline":
        basis = np.asarray(
            patsy.dmatrix(
                'cr(x, df=5, constraints="center") - 1',
                {"x": frame["dice_clean"].to_numpy()},
            )
        )
        for j in range(basis.shape[1]):
            d[f"s{j}"] = basis[:, j]
    for name, col in (extra or {}).items():
        d[name] = col
    return pd.DataFrame(d, index=frame.index)


def fe(frame, outcome, clean, extra_fn=None, terms=("base", "apex"), n_boot=N_BOOT):
    """Patient fixed-effects OLS (within transform) with a patient-cluster bootstrap."""
    extra = extra_fn(frame) if extra_fn else None
    X = design(frame, clean, extra)
    pid = frame["case_id"]
    x = (X - X.groupby(pid).transform("mean")).to_numpy()
    y = (frame[outcome] - frame[outcome].groupby(pid).transform("mean")).to_numpy()
    codes, uniq = pd.factorize(pid)
    n, k = len(uniq), x.shape[1]
    xtx = np.zeros((n, k, k))
    xty = np.zeros((n, k))
    np.add.at(xtx, codes, x[:, :, None] * x[:, None, :])
    np.add.at(xty, codes, x * y[:, None])
    point = np.linalg.lstsq(xtx.sum(0), xty.sum(0), rcond=None)[0]
    rng = np.random.default_rng(SEED)
    draws = np.empty((n_boot, k))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        draws[b] = np.linalg.lstsq(np.tensordot(w, xtx, 1), w @ xty, rcond=None)[0]
    cols = list(X.columns)
    out = {"n_patients": n, "n_slices": len(frame)}
    for t in terms:
        j = cols.index(t)
        out[t] = point[j]
        out[t + "_lo"] = np.percentile(draws[:, j], 2.5)
        out[t + "_hi"] = np.percentile(draws[:, j], 97.5)
    return out


def groups(frame):
    out = [(c, frame[frame["class"] == c]) for c in ("WG", "TZ+CZ", "PZ")]
    wg = frame[frame["class"] == "WG"]
    out += [
        ("WG manual", wg[wg["source"] == "in-house"]),
        ("WG PI-CAI", wg[wg["source"] == "PI-CAI"]),
    ]
    return out


def pad(f):
    return (Z_STRIDE - f["total_slices"] % Z_STRIDE) % Z_STRIDE


def main():
    rows = []
    fg = load_slices(ROOT, "fgsm", 0.1)
    for name, g in groups(fg):
        for clean in ("none", "linear", "spline"):
            rows.append(
                {
                    "analysis": "fe_fgsm_0.1",
                    "group": name,
                    "clean": clean,
                    **fe(g, "dice_drop", clean),
                }
            )
    ov = []
    for name, g in groups(fg)[:3]:
        lo = g.loc[g["anatomical_region"] == "Mid", "dice_clean"].quantile(0.05)
        for r in ("Base", "Mid", "Apex"):
            s = g.loc[g["anatomical_region"] == r, "dice_clean"]
            ov.append(
                {
                    "group": name,
                    "region": r,
                    "median": s.median(),
                    "q25": s.quantile(0.25),
                    "q75": s.quantile(0.75),
                    "mid_p05": lo,
                    "share_below_mid_p05": (s < lo).mean(),
                    "n": len(s),
                }
            )
        cs = g[g["dice_clean"] >= lo]
        for clean in ("linear", "spline"):
            rows.append(
                {
                    "analysis": "fe_fgsm_0.1_common_support",
                    "group": name,
                    "clean": clean,
                    **fe(cs, "dice_drop", clean),
                }
            )
    pd.DataFrame(ov).to_csv(OUT / "revision_clean_overlap.csv", index=False)
    wg = fg[fg["class"] == "WG"]

    def man(f):
        m = f["source"] == "in-house"
        return {
            "base_x_manual": ((f["anatomical_region"] == "Base") & m)
            .astype(float)
            .to_numpy(),
            "apex_x_manual": ((f["anatomical_region"] == "Apex") & m)
            .astype(float)
            .to_numpy(),
        }

    for clean in ("linear", "spline"):
        rows.append(
            {
                "analysis": "fe_wg_label_interaction",
                "group": "WG",
                "clean": clean,
                **fe(
                    wg,
                    "dice_drop",
                    clean,
                    man,
                    terms=("base", "apex", "base_x_manual", "apex_x_manual"),
                ),
            }
        )
    for arm in ("pgd", "auto_pgd"):
        f2 = load_slices(ROOT, arm, 0.02)
        for name, g in groups(f2)[:3]:
            for clean in ("linear", "spline"):
                rows.append(
                    {
                        "analysis": f"fe_{arm}_0.02",
                        "group": name,
                        "clean": clean,
                        **fe(g, "dice_drop", clean),
                    }
                )
    padrows = []

    def padded(f):
        return {
            "base_x_padded": ((f["anatomical_region"] == "Base") & (pad(f) > 0))
            .astype(float)
            .to_numpy()
        }

    for name, g in groups(fg)[:3]:
        per_case = g.assign(p=pad(g)).groupby("case_id")["p"].first()
        depth = g.groupby("case_id")["total_slices"].first()
        padrows.append(
            {
                "group": name,
                **{f"cases_pad{v}": int((per_case == v).sum()) for v in range(4)},
                "max_total_slices": int(depth.max()),
                "cases_at_24": int((depth == 24).sum()),
            }
        )
        for clean in ("linear", "spline"):
            rows.append(
                {
                    "analysis": "fe_fgsm_0.1_padding_interaction",
                    "group": name,
                    "clean": clean,
                    **fe(
                        g,
                        "dice_drop",
                        clean,
                        padded,
                        terms=("base", "apex", "base_x_padded"),
                    ),
                }
            )
            rows.append(
                {
                    "analysis": "fe_fgsm_0.1_unpadded_only",
                    "group": name,
                    "clean": clean,
                    **fe(g[pad(g) == 0], "dice_drop", clean),
                }
            )

    # (g) FGSM - Noise excess, linear and spline, every group (Table I Exc. columns)
    nz = load_slices(ROOT, "noise", 0.1)
    paired = fg.merge(
        nz[["class", "case_id", "slice_idx", "dice_drop"]].rename(
            columns={"dice_drop": "noise_dice_drop"}
        ),
        on=["class", "case_id", "slice_idx"],
        how="inner",
        validate="one_to_one",
    )
    assert len(paired) == len(fg) == len(nz)
    paired["excess"] = paired["dice_drop"] - paired["noise_dice_drop"]
    for name, g in groups(paired):
        for clean in ("linear", "spline"):
            rows.append(
                {
                    "analysis": "fe_excess_0.1",
                    "group": name,
                    "clean": clean,
                    **fe(g, "excess", clean),
                }
            )
    # (h) coarsened within-patient matching on area quartile x clean-Dice bin
    cem = []
    for name, g in groups(fg)[:3]:
        g = g.copy()
        g["aq"] = pd.qcut(g["area_mm2"], 4, labels=False)
        g["cb"] = pd.cut(g["dice_clean"], [-0.01, 0.8, 0.9, 0.95, 1.01], labels=False)
        cell = (
            g.groupby(["case_id", "aq", "cb", "anatomical_region"])["dice_drop"]
            .mean()
            .unstack()
        )
        for reg in ("Base", "Apex"):
            d = (cell[reg] - cell["Mid"]).dropna()
            per_patient = d.groupby(level=0).mean()
            rng = np.random.default_rng(SEED)
            v = per_patient.to_numpy()
            boots = [rng.choice(v, len(v)).mean() for _ in range(N_BOOT)]
            cem.append(
                {
                    "group": name,
                    "term": f"{reg}_vs_Mid",
                    "estimate": v.mean(),
                    "ci95_low": np.percentile(boots, 2.5),
                    "ci95_high": np.percentile(boots, 97.5),
                    "n_patients": len(v),
                    "n_cells": len(d),
                }
            )
    pd.DataFrame(cem).to_csv(OUT / "revision_coarsened_matching.csv", index=False)
    pd.DataFrame(padrows).to_csv(OUT / "revision_padding.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "revision_fe.csv", index=False)
    pz = []
    for arm, eps in (("fgsm", 0.02), ("noise", 0.1)):
        f = load_slices(ROOT, arm, eps)
        f = f[f["class"] == "PZ"]
        pm = f.groupby(["case_id", "anatomical_region"])["dice_drop"].mean().unstack()
        both = pm.dropna(subset=["Base", "Mid"])
        pz.append(
            {
                "arm": arm,
                "epsilon": eps,
                "mid_mean": pm["Mid"].mean(),
                "base_mean": pm["Base"].mean(),
                "paired_base_minus_mid": (both["Base"] - both["Mid"]).mean(),
                "n_pairs": len(both),
            }
        )
    pd.DataFrame(pz).to_csv(OUT / "revision_pz_matched_damage.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
