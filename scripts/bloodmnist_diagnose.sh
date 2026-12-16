#!/usr/bin/env bash
# Why does the original method lose to random real images on BloodMNIST?
# Repairs sharpness, color, or both in the existing distilled set (no new
# distillation) and re-evaluates on val.  Finished steps are skipped.
#   bash scripts/bloodmnist_diagnose.sh
set -euo pipefail
ROOT=${ROOT:-data}
SETS=outputs/bloodmnist
RES=results/bloodmnist/val

for MODE in blur color both; do
  SET=dinov3_noise_${MODE}_ipc10
  [ -f "$SETS/$SET/repair.json" ] || python -m src.tools.repair_set --mode $MODE --set $SETS/dinov3_noise_ipc10 --data_dir "$ROOT/bloodmnist/train" --out_dir "$SETS/$SET"
done

# One seed of every variant first, so a first answer is available early.
for SEED in 42 43 44; do
  for MODE in blur color both; do
    SET=dinov3_noise_${MODE}_ipc10
    OUT=$RES/${SET}_seed$SEED.json
    [ -f "$OUT" ] || python -m src.evaluation.train_dc --data "$SETS/$SET" --dataset bloodmnist --data_root "$ROOT" --seed $SEED --out "$OUT"
  done
done

grep -H final_top1 "$RES"/*.json
