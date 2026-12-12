#!/bin/bash
# Full experiment after pose extraction: caches -> training (3 seeds; R(2+1)D 1 seed) -> fusion -> significance -> report.
# GPU steps run one after another; CPU-only steps (r3d cache, stage features, stage model) run alongside them.
# Master log: outputs/logs/full_run.log; one log per step in outputs/logs/run_<step>.log.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=outputs/logs
mkdir -p $LOG
export PYTHONUNBUFFERED=1

step() {  # step <name> <command...>
  local name=$1; shift
  echo "START $name $(date '+%F %T')" >> $LOG/full_run.log
  "$@" > $LOG/run_$name.log 2>&1
  local rc=$?
  echo "END   $name exit=$rc $(date '+%F %T')" >> $LOG/full_run.log
  return $rc
}

while pgrep -f scripts/extract_pose.py > /dev/null; do sleep 30; done
echo "=== full run $(date '+%F %T')" >> $LOG/full_run.log

if [ "${1:-}" = "--fresh" ]; then  # drop everything that depends on stages, caches or trained weights
  rm -rf data/cache/frames data/cache/objects data/cache/r3d data/cache/features.csv outputs/checkpoints \
         outputs/results/predictions outputs/results/frames outputs/results/stgcn outputs/results/r2plus1d \
         outputs/results/stage outputs/results/fusion outputs/results/significance outputs/results/figures \
         outputs/results/summary.md outputs/results/summary.json
  echo "fresh: caches and trained models removed" >> $LOG/full_run.log
fi

# CPU: frames for R(2+1)D (16 per clip around the main gesture)
( step cache_r3d $PY scripts/cache_r3d.py --workers 6 ) &
CPU1=$!

# GPU: objects in the hand+mouth region, then the CPU stage-feature chain can start
step objects $PY scripts/extract_objects.py --overwrite
(
  step stage_stats $PY scripts/stage_stats.py --workers 4 --show 0
  step build_features $PY scripts/build_features.py --workers 4
  for s in 0 1 2; do step stage_model_seed$s $PY scripts/train_stage_model.py --seed $s; done
) &
CPU2=$!

# GPU: ResNet-50 frame features, then the sequence models
step frame_features $PY scripts/extract_frame_features.py
for s in 0 1 2; do step frames_seed$s $PY scripts/train_temporal.py --seed $s; done
for s in 0 1 2; do step stgcn_seed$s $PY scripts/train_stgcn.py --seed $s; done
wait $CPU1
step r2plus1d_seed0 $PY scripts/train_r2plus1d.py --seed 0
wait $CPU2

step fusion $PY scripts/train_fusion.py
step significance $PY scripts/significance.py --recompute
step evaluate $PY scripts/evaluate.py
step report $PY scripts/make_report.py
echo "=== done $(date '+%F %T')" >> $LOG/full_run.log
