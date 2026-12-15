#!/usr/bin/env bash
# BloodMNIST baselines at IPC 10: random, herding, and the full-data upper bound.
# Finished steps are skipped, so an interrupted run can simply be started again.
#   bash scripts/bloodmnist_baselines.sh              # evaluate on val (development)
#   SPLIT=test bash scripts/bloodmnist_baselines.sh   # evaluate on test (final table only)
set -euo pipefail
ROOT=${ROOT:-data}
IPC=${IPC:-10}
SPLIT=${SPLIT:-val}
BACKBONE=${BACKBONE:-dinov3}
SETS=outputs/bloodmnist
RES=results/bloodmnist/$SPLIT

python -m src.tools.prepare_bloodmnist --root "$ROOT"

evaluate() { # SET SEED OUT
  [ -f "$3" ] || python -m src.evaluation.train_dc --data "$1" --dataset bloodmnist --data_root "$ROOT" --split "$SPLIT" --seed "$2" --out "$3"
}

# Random: three different selections, each trained with its own seed.
for S in 0 1 2; do
  SET=$SETS/random_s${S}_ipc$IPC
  [ -f "$SET/selection.json" ] || python -m src.baselines.coreset_image --method random --seed $S --ipc "$IPC" --data_dir "$ROOT/bloodmnist/train" --out_dir "$SET"
  evaluate "$SET" $((42 + S)) "$RES/random_ipc${IPC}_seed$((42 + S)).json"
done

# Herding: one deterministic selection, three training seeds.
SET=$SETS/herding_${BACKBONE}_ipc$IPC
[ -f "$SET/selection.json" ] || python -m src.baselines.coreset_image --method herding --backbone "$BACKBONE" --ipc "$IPC" --data_dir "$ROOT/bloodmnist/train" --out_dir "$SET"
for SEED in 42 43 44; do
  evaluate "$SET" $SEED "$RES/herding_${BACKBONE}_ipc${IPC}_seed$SEED.json"
done

# Upper bound: the whole training split.
for SEED in 42 43 44; do
  OUT=$RES/full_seed$SEED.json
  [ -f "$OUT" ] || python -m src.evaluation.train_full --dataset bloodmnist --data_root "$ROOT" --split "$SPLIT" --seed $SEED --out "$OUT"
done

grep -H final_top1 "$RES"/*.json
