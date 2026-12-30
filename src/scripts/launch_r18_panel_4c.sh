#!/usr/bin/env bash
# R18: three further attackers on both axes, on the four-card 3090 host.
# Protocol and analysis are registered in docs/Design.md. Every job is
# resumable: the runners flush one row at a time and skip completed keys, so
# after an interruption this script is simply run again.
#
#   DATA_REPO=<checkout holding data/msls and the checkpoints> \
#   bash src/scripts/launch_r18_panel_4c.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${DATA_REPO:?set DATA_REPO}/data/msls"
MANIFEST="$ROOT/manifest_all8.jsonl"
CKPT="$DATA_REPO/src/outputs/sensnet_final.pt"
PY="${PY:-python3}"
OUT="$REPO/src/outputs/r18"
LOGS="$REPO/logs_r18"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-2}"
mkdir -p "$OUT" "$LOGS"
free_mb=$(df -Pm "$OUT" | awk 'NR==2 {print $4}')
free_inodes=$(df -Pi "$OUT" | awk 'NR==2 {print $4}')
if [ "$free_mb" -lt 5000 ] || [ "$free_inodes" -lt 20000 ]; then
  echo "[abort] too little space or too few inodes under $OUT" >&2; exit 1
fi
LOCKS="$LOGS/locks_$(date +%s)"; mkdir "$LOCKS"
PLACEMENTS="uniform learned oracle_grad anti_oracle_grad saliency center random_fixed edge margin_oracle anti_margin_oracle"

JOBS="$LOCKS/jobs.txt"; : > "$JOBS"
for bb in dinov2salad eigenplaces dinov2_vitb14; do
  echo "dir_$bb src/scripts/run_direction_transfer_study.py --manifest $MANIFEST --root $ROOT --eval_backbone $bb --surrogates resnet50 vgg16 cosplace --objective self --seeds 1234 5678 9012 --gallery_batch 32 --conditions isotropic white_box transfer_3 --output $OUT/dir_$bb.csv" >> "$JOBS"
  echo "alloc_$bb src/scripts/run_optimised_allocation_study.py --manifest $MANIFEST --root $ROOT --eval_backbone $bb --surrogates resnet50 vgg16 cosplace --noise_mode expectation --seeds 1234 5678 9012 --batch 4 --gallery_batch 32 --steps 20 --double_steps 40 --conditions uniform opt_transfer --output $OUT/alloc_$bb.csv" >> "$JOBS"
done
for sd in 1234 1235 1236; do
  for bb in dinov2salad eigenplaces dinov2_vitb14; do
    echo "place_${bb}_s$sd src/scripts/run_placement_rule_study.py --checkpoint $CKPT --manifest $MANIFEST --root $ROOT --backbones $bb --placements $PLACEMENTS --seeds $sd --gallery_batch 32 --output_dir $OUT/place_${bb}_s$sd" >> "$JOBS"
  done
done

# The two margin rules the published MixVPR column never had.
for sd in 1234 1235 1236; do
  echo "margin_mixvpr_s$sd src/scripts/run_placement_rule_study.py --checkpoint $CKPT --manifest $MANIFEST --root $ROOT --backbones mixvpr --placements uniform margin_oracle anti_margin_oracle --seeds $sd --gallery_batch 32 --output_dir $OUT/margin_mixvpr_s$sd" >> "$JOBS"
done

# JOB_FILTER (extended regex on the job name) restricts a relaunch.
if [ -n "${JOB_FILTER:-}" ]; then
  grep -E "^(${JOB_FILTER}) " "$JOBS" > "$JOBS.sel"; mv "$JOBS.sel" "$JOBS"
fi

worker() {  # gpu slot
  while read -r name cmd; do
    mkdir "$LOCKS/$name" 2>/dev/null || continue
    echo "[start] $name gpu$1 $(date +%H:%M:%S)" >> "$LOGS/status.log"
    rc=0
    CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      $PY $cmd < /dev/null >> "$LOGS/$name.log" 2>&1 || rc=$?
    echo "[done] $name exit=$rc $(date +%H:%M:%S)" >> "$LOGS/status.log"
  done < "$JOBS"
}
cd "$REPO"
for slot in $(seq 1 "$SLOTS_PER_GPU"); do
  for gpu in 0 1 2 3; do worker "$gpu" & sleep 3; done
done
wait
echo "[alldone] $(date +%H:%M:%S)" >> "$LOGS/status.log"
