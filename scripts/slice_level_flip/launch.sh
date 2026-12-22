#!/usr/bin/env bash
# Moved-padding FGSM runs for the slice-level EMBC paper, one job at a time, zones before WG, into
# results/slice_level_flip/<mode>/fgsm (never results/camera_ready_assd).
#   published: the paper's set-up, re-run so that both arms come from the same device and code and
#              carry the boundary-flips sidecar (flipped voxels, reference perimeter).
#   pad-apex:  same orientation, nnU-Net's model-grid zero padding at the apex end instead of the
#              base end; unpadded volumes must reproduce the published arm exactly.
#   flip:      (optional, MODES="published pad-apex flip") mirrors every volume along the slice
#              axis, which also changes the orientation the model sees.
# Each job starts only if torch reports enough free VRAM. The probe runs at job start only. NVML is
# broken on this host, so an out-of-memory error would crash the job. If the probe fails or VRAM is
# short, the script stops at once; finished jobs are skipped on the next call.
# Usage (repository root): bash scripts/slice_level_flip/launch.sh
# CPU (no VRAM probe, GPU hidden): DEVICE=cpu OMP_NUM_THREADS=14 MODES=pad-apex bash scripts/slice_level_flip/launch.sh
# Then: python scripts/slice_level_flip/analyze_flip.py results/slice_level_flip/published \
#           results/slice_level_flip/pad-apex
#
# Decision rule, written on 21 Dec 2026 after the 5-case CPU smoke test and before the 40-case
# smoke output was read. That output (22 padded WG fold-0 patients, CPU, pad-apex minus published)
# then showed base -0.016 and apex -0.007, a pattern that fits neither branch 2 nor branch 3. The
# proposal to judge branch 2 on the base x padded change alone, with apex as secondary, came after
# that peek and awaits the author's decision; branches are unchanged until then. Later the same day,
# smoke outputs for 20 zones fold-0 cases and a smoke run of analyze_flip.py (60 patients, CPU)
# were also read; they test the code, not the hypotheses.
# All fits are the paper's adjusted fixed-effects model at eps = 0.1 unless
# stated; "change" is pad-apex minus published with a paired 95% CI (same patients, shared draws).
# Published padding interaction: base x padded = 0.029-0.041.
#  1. Anatomical base effect in padded patients: in pad-apex, the base effect in padded volumes
#     keeps a 95% CI above 0.
#  2. Padding adds to the base effect: the change in base x padded is negative and the change in
#     apex x padded is positive, both with CIs that exclude 0.
#  3. Patient composition instead (563 of 595 padded WG volumes are PI-CAI): both changes have CIs
#     that include 0.
#  4. Model weaker at the base, not only the metric: in published, the adjusted base effect on
#     flipped voxels per mm of reference boundary keeps a 95% CI above 0. This outcome removes
#     Dice's divide-by-area penalty but still depends on size when the flipped band is not thin,
#     so the adjusted fit, not the region-only fit, carries the claim.
#  Control: unpadded volumes in pad-apex must equal published (change 0 in dice_unpadded_only).
set -uo pipefail
cd "$(dirname "$0")/../.."
DEVICE=${DEVICE:-cuda}
export PYTHONUNBUFFERED=1
if [ "$DEVICE" = cpu ]; then export CUDA_VISIBLE_DEVICES=""; fi
need_gb() { if [ "$1" = zones ]; then echo 40; else echo 50; fi; }
free_gb() { PYTHONPATH=src python -c "import torch; print(int(torch.cuda.mem_get_info()[0] / 1e9))" 2>/dev/null; }
for m in zones wg; do
  for mode in ${MODES:-published pad-apex}; do
    out=results/slice_level_flip/$mode/fgsm
    mkdir -p "$out/logs"
    for f in 0 1 2 3 4; do
      if [ -f "$out/${m}_fold${f}/${m}_fold${f}_boundary_flips_fgsm.csv" ]; then
        echo "skip $mode $m fold$f (done)"; continue
      fi
      have=n/a
      if [ "$DEVICE" = cuda ]; then
        have=$(free_gb); want=$(need_gb "$m")
        if ! [[ "$have" =~ ^[0-9]+$ ]]; then
          echo "stop: the VRAM probe failed before $mode $m fold$f"; exit 1
        fi
        if [ "$have" -lt "$want" ]; then
          echo "stop: $mode $m fold$f needs ${want} GB free VRAM, ${have} GB free"; exit 1
        fi
      fi
      echo "$(date '+%F %T') start $mode $m fold$f on $DEVICE (free VRAM: ${have} GB)"
      if ! PYTHONPATH=src python scripts/slice_level_flip/run_flip_fgsm.py --model "$m" --fold "$f" \
          --mode "$mode" --device "$DEVICE" --output-dir "$out" > "$out/logs/${m}_fold${f}.log" 2>&1; then
        echo "$(date '+%F %T') FAILED $mode $m fold$f, see $out/logs/${m}_fold${f}.log"; exit 1
      fi
      echo "$(date '+%F %T') done $mode $m fold$f"
    done
  done
done
echo "all jobs done"
