# Adversarial Robustness of nnU-Net for Prostate MRI Segmentation

Code for the paper:

> K. K. Apostolidis, V. C. Pezoulas, N. S. Tachos, D. I. Zaridis, E. Mylona, K. Marias, M. Tsiknakis, and D. I. Fotiadis,
> **"Adversarial Vulnerability of nnU-Net Prostate MRI Segmentation Is Concentrated at the Base and Apex."**

We attack two 3D nnU-Net v2 models, one for the whole gland (WG) and one for the prostate zones (TZ+CZ and PZ), with
the Fast Gradient Sign Method (FGSM). We then measure where along the gland (base, mid-gland, apex) the segmentation
breaks down, and how the foreground area of a slice relates to its loss in Dice.

## What is in this repository

| Included | Where |
|----------|-------|
| Source code (attacks, evaluation, metrics, slice-level analysis, segmentation pipeline) | `src/mri_prostate_seg/` |
| Attack implementations | `src/mri_prostate_seg/attacks/` |
| Attack hyper-parameters | `configs/attacks/*.json` |
| Model definitions (dataset, trainer, ε grid) | `configs/models/wg.json`, `configs/models/zones.json` |
| Runnable experiment scripts | `experiments/` |
| nnU-Net plans of the trained models | `nnUnet_paths/nnUNet_results/<Dataset>/nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json` |
| 5-fold cross-validation assignments | `nnUnet_paths/nnUNet_preprocessed/<Dataset>/splits_final.json` |

**Not included:**

- **Imaging data.** The WG model was trained on 951 cases from the public PI-CAI dataset
  ([Zenodo](https://zenodo.org/records/6624726)) and 445 cases from a multi-center in-house cohort. The zonal model was
  trained on 603 cases: the same 445 in-house cases and the 158 cases of the public Prostate158 dataset
  ([paper](https://doi.org/10.1016/j.compbiomed.2022.105817)). The in-house data are not publicly available.
- **Trained checkpoints.** These are available from the corresponding author on reasonable request.

## The two models

| | Whole gland (WG) | Zones |
|--|------------------|-------|
| nnU-Net dataset | `Dataset016_WgSegmentationPNetAndPicai` | `Dataset019_ProstateZonesSegmentationWgFilteredLessDilated` |
| Configuration | `3d_fullres` | `3d_fullres` |
| Labels | 0 background, 1 WG | 0 background, 1 TZ+CZ, 2 PZ |
| Cases | 1,396 | 603 |
| Per fold (train / validation) | ≈1,117 / 279 | ≈482 / 121 |

Each model was trained once per fold (5 checkpoints per model). Each checkpoint is attacked on its own validation
fold, so every case is evaluated exactly once.

## Setup

**1. Install**

```bash
git clone https://github.com/KosmasApostolidis/nnunet-prostate-adversarial-robustness.git
cd nnunet-prostate-adversarial-robustness
pip install -r requirements.txt    # pinned: torch 2.10.0 (CUDA 12.8 wheels, see dockerfile), nnunetv2 2.6.4, numpy 1.26.2
pip install -e .                   # optional; without it, prefix commands with PYTHONPATH=src
```

An NVIDIA GPU is needed for the attack evaluations.

**2. Point nnU-Net at the bundled folders**

```bash
export nnUNet_raw="$PWD/nnUnet_paths/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUnet_paths/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUnet_paths/nnUNet_results"
```

**3. Add the checkpoints and data**

Put each checkpoint next to the plans that are already there:

```
nnUnet_paths/nnUNet_results/<Dataset>/nnUNetTrainer__nnUNetPlans__3d_fullres/
├── plans.json            (provided)
├── dataset.json          (provided)
└── fold_<N>/checkpoint_final.pth
```

If you are retraining on your own data instead, run `nnUNetv2_plan_and_preprocess` and keep the provided
`splits_final.json`. nnU-Net then uses these folds instead of generating new ones.

## Reproducing the paper

All commands are run from the repository root. Add `--max-samples 5` to any of them for a quick smoke test.

The slice-level analyses (Figs. 1–2 and every statistic in the text) come from one runner,
`experiments/slice_vulnerability_analysis.py`, followed by the analysis scripts in the table below. The runner attacks each case natively at
every ε (nothing is projected down from a larger budget) and writes per-slice and per-case CSVs. In the per-case CSVs HD95 and ASD are in
physical mm (ASD is the symmetric `medpy.assd`); in the per-slice CSVs they are in pixels (0.5 mm in-plane), and
`slice_statistics.py` converts the per-slice ASD change to mm.

| Paper result | Command |
|--------------|---------|
| Everything below, all folds, then aggregated | `PARALLEL=4 bash scripts/run_paper_attacks.sh` |
| One arm, one model, one fold | `python experiments/slice_vulnerability_analysis.py --model wg --fold <N> --attack <arm> --seed 42 --output-dir results/paper/<arm>` |
| Regional ΔDice, Spearman, area-quartile contrasts | `python experiments/camera_ready_analysis.py --root results/paper --arms fgsm noise pgd auto_pgd` |
| Prediction flip (adversarial vs clean prediction) | `python experiments/prediction_flip_analysis.py --attack <fgsm\|noise> --model <wg\|zones> --fold <N> --output-dir results/paper/prediction_flip` |
| Area- and clean-Dice-adjusted contrasts, FGSM − noise, label-source split, ASD change, flip statistics | `python experiments/slice_statistics.py --root results/paper --flip-root results/paper/prediction_flip` |
| Adjusted model (linear clean Dice; area only), common support, area- and clean-Dice-matched contrasts, base × padded | `python experiments/slice_statistics_revision.py` |
| Region-only model (base and apex, no area or clean-Dice terms) | `python experiments/slice_region_only_fe.py` |
| Pooled and within-patient Spearman ρ (area vs ΔDice) with patient-cluster CIs | `python experiments/slice_within_patient_spearman.py` |
| Robustness refits: per fold, other region cut points, without border-touching glands, without zero-clean-Dice slices; empty predictions | `python experiments/slice_statistics_robustness.py` |
| Refit with the log reference perimeter-to-area ratio added | `python experiments/slice_perimeter_refit.py` |
| CIs of the first, central and last position bins | `python experiments/slice_end_bin_ci.py` |
| Moved-padding runs (both arms, all folds), then their refits, the flipped-voxel outcome and the last two rows of Table II | `bash scripts/slice_level_flip/launch.sh`, then `python scripts/slice_level_flip/analyze_flip.py results/slice_level_flip/published results/slice_level_flip/pad-apex` |

The scripts from `slice_statistics_revision.py` down (added in `v1.0.2-embc2027` to `v1.0.4-embc2027`; `v1.0.5-embc2027` adds the spline row of Table II) read the per-slice CSVs from
`results/camera_ready_assd/<arm>/`, so run the attacks with `OUT=results/camera_ready_assd`, and they write to
`results/camera_ready_assd/analysis/`. Run `slice_statistics_revision.py` first: it reads all four arms, the others import
its model, and `slice_region_only_fe.py` checks its area-only and adjusted fits against `revision_fe.csv`. They also need
`patsy` (`pip install patsy`). `slice_perimeter_refit.py` also reads the preprocessed reference masks and raw T2W images
under `nnUnet_paths/`, which are not released.

The moved-padding runs repeat the FGSM attack with nnU-Net's zero slices at the apex end instead of the base end. The
decision rule, and which small test runs had been read when it was written, are in the header of `launch.sh`. The paper's
runs used the CPU (`DEVICE=cpu`) for both arms: against the GPU runs, regional means agree to within 0.001 Dice, but
single slices can differ by up to 0.2.

The paper reports FGSM only, mainly at ε = 0.1, with Fig. 1 at every ε. The noise, PGD and Auto-PGD arms are not part of
it. The whole-volume results of an earlier, longer version (PGD and Auto-PGD Dice tables, qualitative grid) can still be
produced with `camera_ready_analysis.py` and `experiments/generate_camera_ready_fig3.py`.

`<arm>` is one of `noise` (random ±ε sign noise), `fgsm`, `pgd` (random start, step 2.5ε/k, k = 20) or `auto_pgd`
(Croce & Hein's Auto-PGD, Dice + CE objective, k = 20); `--model` is `wg` or `zones`; `<N>` = 0–4. The ε grid is
{0, 0.02, 0.04, 0.06, 0.08, 0.1} in z-score units. The seed is 42 throughout, but cuDNN is not forced into deterministic
mode, so single iterative-attack cases can differ between GPU runs; fold-level aggregates agree to within about 0.002 Dice.
The iterative arms take several GPU-hours per fold.

## Reproducing the ResEnc paper (EMBC 2027)

"Adversarial Robustness of nnU-Net Prostate MRI Segmentation Is Associated with Batch Size" compares nnU-Net with the ResEnc-M/L/XL presets. Their plans are in `nnUnet_paths/nnUNet_results/<dataset>/nnUNetTrainer__nnUNetResEncUNet{M,L,XL}Plans__3d_fullres/`. Weights are not released.

```bash
# attack campaigns: nnU-Net + ResEnc-M/L/XL, WG and zones, five folds
bash scripts/run_resenc_attack_campaigns.sh
# Tables I-II, the decomposition and the per-fold/per-epsilon evidence
PYTHONPATH=src python experiments/analyze_attack_architecture_stats.py \
    --arms fgsm pgd segpgd cospgd dag auto_pgd auto_pgd_r3 sea \
    --output-dir results/blade_attack/attack_comparison/stats_no_blade
PYTHONPATH=src python experiments/analyze_resenc_paper_evidence.py \
    --output-dir results/blade_attack/attack_comparison/stats_no_blade
PYTHONPATH=src python experiments/analyze_resenc_revision_evidence.py
# margin-loss / 100-iteration and transfer checks (WG fold 0, every 9th case)
for a in unet resenc_m resenc_xl; do
  PYTHONPATH=src python experiments/resenc_attack_sanity_subset.py --arch $a --every 9 \
      --runs dice_ce:20 dice_ce:100 margin:20 margin:100 \
      --output-dir results/blade_attack/attack_comparison/stats_no_blade/revision/attack_sanity
done
PYTHONPATH=src python experiments/resenc_transfer_subset.py \
    --output-dir results/blade_attack/attack_comparison/stats_no_blade/revision/attack_sanity
PYTHONPATH=src python experiments/analyze_resenc_round3_evidence.py
# zonal input region = reference zone mask dilated by a 5-voxel ball
python experiments/check_zonal_confinement_source.py --n 12
# figures
PYTHONPATH=src python experiments/plot_resenc_paper_figures.py --fig1-metrics   # Fig. 1 (from revision/E36)
```

## Attacks

The slice-level paper reports FGSM only. FGSM, PGD and Auto-PGD (`auto_pgd.py`) all run through
`src/mri_prostate_seg/experiments/slice_vulnerability/perturbations.py`. The others are implemented, configured and
runnable through `experiments/pgd_adversarial_evaluation.py --attack <name>`.

| `--attack` | Module | Attack |
|------------|--------|--------|
| — (separate script) | `fgsm.py` | FGSM: one signed-gradient step |
| `pgd` | `pgd.py` | PGD, L∞ |
| `auto_pgd` | `auto_pgd.py` | Auto-PGD (Croce & Hein, ICML 2020), ported to 3D segmentation |
| `a_pgd` | `a_pgd_campaign.py` | adaptive-step PGD (AS-PGD); used in an earlier version of the paper, not in the current one |
| `apgd_updated` | `apgd_updated.py` | AS-PGD with a cosine step-size schedule |
| `segpgd` | `segpgd.py` | SegPGD (Gu et al., ECCV 2022) |
| `cospgd` | `cospgd.py` | CosPGD (Agnihotri et al., ICML 2024) |
| `dag` | `dag.py` | Dense Adversary Generation (Xie et al., ICCV 2017) |
| `sea` | `sea.py` | Segmentation Ensemble Attack (Croce et al., 2023) |
| `alma_prox` | `alma_prox.py` | ALMA prox minimum-norm attack (Rony et al., CVPR 2023) |
| `blade`, `blade1`, `blade_mm`, `blade_boundary`, `blade_frontier` | `blade_legacy.py`, `blade_updated.py`, `blade_mm.py` | BLADE: boundary-weighted ascending-ε ladder ensemble |

Notes:

- `a_pgd_campaign.py` is frozen so that the earlier AS-PGD numbers stay reproducible. `a_pgd.py` is a corrected
  version with a different best-iterate rule, which makes it a weaker attack. Use it for new work.
- `auto_pgd_plus.py` is a documented negative result (weaker than `auto_pgd`). It is kept for reference only.

## Repository layout

```
├── src/mri_prostate_seg/       main package
│   ├── attacks/                attack implementations
│   ├── eval/, metrics/         evaluation loop, Dice / HD95 / ASD
│   ├── experiments/            slice-vulnerability and perturbation analyses
│   ├── models/, pipeline/      nnU-Net loading and two-stage (WG → zones) inference
│   └── cli/                    console-script entry points
├── experiments/                runnable scripts (evaluation, statistics, figures)
├── configs/                    attack and model configurations
├── nnUnet_paths/               nnU-Net plans, dataset descriptors, fold splits
├── training/                   custom nnU-Net trainers (reference copies)
├── scripts/                    data-preparation and bookkeeping utilities
├── Utils/, __main__.py         segmentation-app entry point (Docker)
└── tests/                      unit and integration tests
```

## Tests

```bash
PYTHONPATH=src python -m pytest
```

## License

Apache License 2.0. See `LICENSE`.
