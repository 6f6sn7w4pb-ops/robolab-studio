#!/usr/bin/env bash
# Validation curve of one training run (LAB_MASTER_PLAN 14.2): evaluate every kept checkpoint on a split of a
# collected lab dataset. For each step directory of the run, in step order: start the openpi bridge with that
# checkpoint, check that /health names it, run scripts/run_p5_eval.py against it, stop the bridge. Then print and
# write OUT_ROOT/curve.json (step, success, part hit, collision with Wilson intervals).
#
# Usage (openpi's location in OPENPI_ROOT; the simulation backend comes from scripts/runtime.sh):
#   scripts/eval_openpi_checkpoints.sh RUN_DIR DATASET OUT_ROOT [SPLITS] [WORKERS] [PORT] [STEPS]
#     RUN_DIR   outputs/openpi_checkpoints/<config>/<exp>   (step directories such as 2000 ... 29999; the parent
#               directory names the training config: pi05_robolab_lora, pi05_robolab_lora_m2 or _m3)
#     DATASET   outputs/lab_2k                                        (collected by scripts/build_lab_dataset.py)
#     OUT_ROOT  outputs/<exp>_validation                              (one evaluation per step: OUT_ROOT/<step>)
#     SPLITS    validation (default)    WORKERS 3 (default; inference is serialized on the GPU)    PORT 8000
#     STEPS     comma-separated step numbers to evaluate (default: every step directory of the run)
#
# The step picked from the validation curve, on the test set (the three test splits and the blocked controls, as M0):
#   scripts/eval_openpi_checkpoints.sh outputs/openpi_checkpoints/pi05_robolab_lora/<exp> outputs/lab_test \
#       outputs/<exp>_test test_instance,test_category,test_part,control 3 8000 <step>
#
# The bridge uses its defaults (seeded noise, deterministic XLA), so evaluating a checkpoint again gives the same
# actions. Every request says that 5 actions of its chunk are executed (--execute-steps 5), and the bridge holds
# only those to its arm range (robolab-action-bounds-v3). A step whose summary.json is finalized is skipped; an
# unfinished one is resumed (run_p5_eval --resume), so the script can simply be started again after an
# interruption. To stop early, send SIGTERM to the running run_p5_eval.py (its main process): it finishes its
# current episodes, then this script stops the bridge and exits.
# Never stop the bridge first: the episodes still running would be recorded as policy errors.
set -u
RUN_DIR=${1:?RUN_DIR}; DATASET=${2:?DATASET}; OUT_ROOT=${3:?OUT_ROOT}
SPLITS=${4:-validation}; WORKERS=${5:-3}; PORT=${6:-8000}; ONLY=${7:-}
# absolute paths, taken relative to the caller's directory: the bridge runs from OPENPI_ROOT and the evaluation from
# the repository root, so a relative path would point somewhere else in each of them
RUN_DIR=$(realpath -e "$RUN_DIR") || exit 1
DATASET=$(realpath -e "$DATASET") || exit 1
OUT_ROOT=$(realpath -m "$OUT_ROOT")
CONFIG=$(basename "$(dirname "$RUN_DIR")")     # openpi_robolab.py writes checkpoints to <base>/<config>/<exp>
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${OPENPI_ROOT:?set OPENPI_ROOT to the openpi checkout (source the lab environment script first)}"
cd "$ROOT"
. scripts/runtime.sh
set +e                                   # runtime.sh turns on errexit; check every step instead
mkdir -p "$OUT_ROOT"
SERVICE=
stop_service() {
  if [ -n "$SERVICE" ] && kill -0 "$SERVICE" 2>/dev/null; then kill -TERM "$SERVICE"; wait "$SERVICE" 2>/dev/null; fi
  SERVICE=
}
trap 'stop_service; exit 130' INT TERM

finalized() {
  "$ROBOLAB_BACKEND_PYTHON" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "finalized")' \
    "$1/summary.json" 2>/dev/null
}

if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
  echo "port $PORT already answers /health; stop that service first" >&2; exit 1
fi
STEPS=$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' -printf '%f\n' | sort -n)
[ -n "$STEPS" ] || { echo "no step directories under $RUN_DIR" >&2; exit 1; }
if [ -n "$ONLY" ]; then
  WANTED=$(printf '%s\n' ${ONLY//,/ } | sort -n -u)
  for STEP in $WANTED; do
    case $STEP in *[!0-9]*) echo "STEPS must be step numbers separated by commas, got $ONLY" >&2; exit 1;; esac
    printf '%s\n' $STEPS | grep -qx "$STEP" \
      || { echo "step $STEP is not a step directory of $RUN_DIR (it has $(echo $STEPS))" >&2; exit 1; }
  done
  STEPS=$WANTED
fi
echo "run $RUN_DIR config $CONFIG steps $(echo $STEPS) dataset $DATASET splits $SPLITS workers $WORKERS"
for STEP in $STEPS; do
  CKPT=$(cd "$RUN_DIR/$STEP" && pwd -P); OUT=$OUT_ROOT/$STEP   # physical path: /health reports it resolved
  if finalized "$OUT"; then echo "step $STEP: already evaluated"; continue; fi
  echo "== step $STEP $(date -u +%FT%TZ)"
  ( cd "$OPENPI_ROOT" && exec env -u VIRTUAL_ENV XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 \
      "$OPENPI_ROOT/.venv/bin/python" "$ROOT/scripts/serve_openpi_bridge.py" --config "$CONFIG" \
      --checkpoint "$CKPT" --port "$PORT" --request-log "$OUT_ROOT/$STEP.requests.jsonl" \
  ) > "$OUT_ROOT/$STEP.service.log" 2>&1 &
  SERVICE=$!
  READY=
  for _ in $(seq 1 120); do
    if HEALTH=$(curl -sf "http://127.0.0.1:$PORT/health" 2>/dev/null); then READY=1; break; fi
    kill -0 "$SERVICE" 2>/dev/null || break
    sleep 5
  done
  if [ -z "$READY" ]; then
    echo "step $STEP: the bridge did not start; see $OUT_ROOT/$STEP.service.log" >&2; stop_service; exit 1
  fi
  if ! printf '%s' "$HEALTH" | "$ROBOLAB_BACKEND_PYTHON" -c \
      'import json, sys; h = json.load(sys.stdin); sys.exit(not (h.get("model_loaded") and h.get("checkpoint") == sys.argv[1]))' \
      "$CKPT"; then
    echo "step $STEP: /health does not name $CKPT: $HEALTH" >&2; stop_service; exit 1
  fi
  if [ -d "$OUT" ]; then
    "$ROBOLAB_BACKEND_PYTHON" scripts/run_p5_eval.py --output-dir "$OUT" --resume
  else
    "$ROBOLAB_BACKEND_PYTHON" scripts/run_p5_eval.py --policy adapter:pi05 --endpoint "http://127.0.0.1:$PORT" \
      --timeout 60 --dataset "$DATASET" --splits "$SPLITS" --execute-steps 5 --workers "$WORKERS" --output-dir "$OUT"
  fi
  RC=$?
  stop_service
  if [ $RC -ne 0 ] || ! finalized "$OUT"; then echo "step $STEP: evaluation did not finish (rc=$RC)" >&2; exit 1; fi
done

"$ROBOLAB_BACKEND_PYTHON" - "$OUT_ROOT" $STEPS <<'PY'
import json, sys
from pathlib import Path

root, steps = Path(sys.argv[1]), sys.argv[2:]
rows = []
for step in steps:
    overall = json.loads((root/step/'summary.json').read_text())['results']['overall']
    rows.append(dict(step=int(step), episodes=overall['episodes'],
                     **{key: dict(count=overall[key]['count'], rate=overall[key]['rate'], ci95=overall[key]['ci95'])
                        for key in ('success', 'part_hit', 'collision')}))
(root/'curve.json').write_text(json.dumps(rows, indent=1)+'\n')
print(f"{'step':>6} {'n':>4} {'success':>16} {'part hit':>16} {'collision':>16}")
for row in rows:
    cells = [f"{row[k]['count']:>4} {row[k]['rate']:6.1%} " for k in ('success', 'part_hit', 'collision')]
    print(f"{row['step']:>6} {row['episodes']:>4} " + ' '.join(f'{c:>16}' for c in cells))
print(json.dumps(dict(event='curve', path=str(root/'curve.json'), steps=len(rows))))
PY
