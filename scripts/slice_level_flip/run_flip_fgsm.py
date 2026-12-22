"""FGSM slice analysis with the model-grid padding moved to the apex end.

--mode published reproduces the paper; --mode pad-apex keeps the orientation and pads at the apex
end; --mode flip mirrors every volume along the slice axis. Tests whether the base effect reported
in the slice-level EMBC paper comes from nnU-Net's zero padding, which the published run puts at
the base end. Writes the per-fold CSVs of experiments/slice_vulnerability_analysis.py (FGSM, seed
42, all budgets, perturbation on every voxel as in the published run) plus a boundary-flips sidecar
(voxels whose label changed between the clean and FGSM predictions, and the reference perimeter
in pixel edges) for the flipped-voxels-per-mm-of-boundary outcome.

Run from the repository root:
  PYTHONPATH=src python scripts/slice_level_flip/run_flip_fgsm.py \\
      --model zones --fold 0 --mode pad-apex --output-dir results/slice_level_flip/pad-apex/fgsm
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mri_prostate_seg.experiments.slice_vulnerability import (  # noqa: E402
    analyze_slice_vulnerability,
)
from mri_prostate_seg.experiments.slice_vulnerability.runner import (  # noqa: E402
    SLICE_MODES,
)
from mri_prostate_seg.utils.seeding import set_seed  # noqa: E402

PUBLISHED_RESULTS = (ROOT / "results" / "camera_ready_assd").resolve()
BOUNDARY_FIELDS = [
    "fold",
    "case_id",
    "slice_idx",
    "class",
    "epsilon",
    "n_flipped",
    "gt_perimeter_px",
]


def write_boundary_sidecar(records: list[dict], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=BOUNDARY_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"  Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", choices=["wg", "zones"], required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--mode", choices=SLICE_MODES, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    if out == PUBLISHED_RESULTS or PUBLISHED_RESULTS in out.parents:
        parser.error("refusing to write into the published results tree")
    set_seed(42)
    pack = analyze_slice_vulnerability(
        args.model,
        torch.device(args.device),
        max_samples=args.max_samples,
        output_dir=str(out),
        fold=args.fold,
        attack="fgsm",
        seed=42,
        slice_mode=args.mode,
    )
    if pack is None:
        raise SystemExit("no validation cases")
    stem = f"{args.model}_fold{args.fold}"
    # Written last: launch.sh treats this file as the job's completion marker.
    write_boundary_sidecar(
        pack["slice_records"], out / stem / f"{stem}_boundary_flips_fgsm.csv"
    )


if __name__ == "__main__":
    main()
