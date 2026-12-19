#!/usr/bin/env bash
# Matched-parameter A/B of the field topologies that have the attention hop.
#
# Every arm gets the same garden, seed, schedule and band recipe, and the
# rule gets the same parameter budget — which means a different hidden
# width per topology: more perception slots, narrower MLP (nca_lm.shapes).
# One GPU, arms in sequence, so step times are comparable as well.
#
# usage: run_ab.sh <garden-dir> <work-dir> [--dry-run] [--resume] [name...]
#   garden-dir  a code garden: shard_*.npy, holdout/, tokenizer.json
#   names       any of: 2d 3d 4d moe   (default: the first three, in that
#               order; moe is the 2D field's rule routed to experts, at the
#               dense rule's budget)
#
# Knobs (environment): AB_DEVICE=0 AB_D_MODEL=256 AB_BUDGET=25000000
#   AB_SEQ=1024 AB_BATCH=4 AB_EPOCHS=1 AB_LR=3e-4 AB_BANDS=8,16,32
#   AB_SAMPLING=inv AB_EVAL_EVERY=2000 AB_EVAL_WINDOWS=512
#   AB_SAVE_EVERY=1000 AB_EXPERTS=8 AB_TOPK=1 AB_AUX=0.01
#   AB_EXTRA="..." (more train.py arguments)

set -uo pipefail
cd "$(dirname "$0")"

GARDEN=${1:?usage: run_ab.sh <garden-dir> <work-dir> [--dry-run] [--resume] [name...]}
WORK=${2:?work dir}
shift 2

DRY=0
RESUME=()
NAMES=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --resume) RESUME=(--resume) ;;
    2d|3d|4d|moe) NAMES+=("$a") ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done
[ ${#NAMES[@]} -eq 0 ] && NAMES=(2d 3d 4d)

AB_DEVICE=${AB_DEVICE:-0}
AB_D_MODEL=${AB_D_MODEL:-256}
AB_BUDGET=${AB_BUDGET:-25000000}
AB_VOCAB=${AB_VOCAB:-32768}
AB_SEQ=${AB_SEQ:-1024}
AB_BATCH=${AB_BATCH:-4}
AB_EPOCHS=${AB_EPOCHS:-1}
AB_LR=${AB_LR:-3e-4}
AB_BANDS=${AB_BANDS:-8,16,32}
AB_SAMPLING=${AB_SAMPLING:-inv}
AB_EVAL_EVERY=${AB_EVAL_EVERY:-2000}
AB_EVAL_WINDOWS=${AB_EVAL_WINDOWS:-512}
AB_SAVE_EVERY=${AB_SAVE_EVERY:-1000}
# No position may add more than this to a band's loss. Early in training a
# deep band's loss is a few 1e5-nat outliers; unclamped, they poisoned the
# first A/B within 200 steps.
AB_CLAMP=${AB_CLAMP:-20}
AB_EXPERTS=${AB_EXPERTS:-8}
AB_TOPK=${AB_TOPK:-1}
AB_AUX=${AB_AUX:-0.01}
AB_EXTRA=${AB_EXTRA:-}

arch_of() {
  case "$1" in
    2d) echo field2d-attn ;;
    3d) echo field3d-attn ;;
    4d) echo field4d-attn ;;
    moe) echo field2d-attn-moe ;;
  esac
}

# Each grid spans the same text: 64-token rows, 256-token planes,
# 8x4x4x2 hyperprisms (128-token layers).
grid_args() {
  case "$1" in
    2d) GRID=(--grid-width 64) ;;
    3d) GRID=(--grid-width 32 --grid-height 8) ;;
    4d) GRID=(--grid-width 8 --grid-height 4 --grid-depth 4 --grid-layers 2) ;;
    moe) GRID=(--grid-width 64) ;;
  esac
}

hidden_for() {
  local experts=1
  case "$1" in *-moe) experts=$AB_EXPERTS ;; esac
  python3 -c "from nca_lm import shapes; print(shapes.matched_hidden('$1', $AB_D_MODEL, $AB_BUDGET, experts=$experts))"
}

run_arm() {
  local name=$1 arch hidden rc
  arch=$(arch_of "$name")
  grid_args "$name"
  hidden=$(hidden_for "$arch") || return 1
  local route=()
  case "$arch" in *-moe) route=(--experts "$AB_EXPERTS" --top-k "$AB_TOPK" --aux-weight "$AB_AUX") ;; esac
  local cmd=(python3 -u train.py --arch "$arch" "${GRID[@]}" "${route[@]}"
    --d-model "$AB_D_MODEL" --hidden "$hidden"
    --shards-dir "$GARDEN" --val-shards-dir "$GARDEN/holdout"
    --tokenizer "$GARDEN/tokenizer.json" --vocab "$AB_VOCAB"
    --seq-len "$AB_SEQ" --batch "$AB_BATCH" --steps 8
    --multi-depth "$AB_BANDS" --band-sampling "$AB_SAMPLING"
    --band-loss-clamp "$AB_CLAMP"
    --epochs "$AB_EPOCHS" --lr "$AB_LR" --dropout 0.0 --patience 1000000
    --eval-every "$AB_EVAL_EVERY" --eval-windows "$AB_EVAL_WINDOWS"
    --save-every "$AB_SAVE_EVERY"
    # The deepest band backpropagates through 32 steps; without per-step
    # checkpointing that alone overflows an 8 GB card.
    --grad-checkpoint --bf16 --num-workers 0 --seed 0 --device cuda \
    --out "$WORK/model-$name.pt"
    "${RESUME[@]}" $AB_EXTRA)
  echo "=== arm $name: $arch, rule budget $AB_BUDGET -> hidden $hidden; start $(date +%T) ==="
  if [ "$DRY" = 1 ]; then
    # A copy-pasteable command line (%q also escapes commas, which a
    # band list is full of and no shell needs).
    { printf '  %q' "${cmd[0]}"; printf ' %q' "${cmd[@]:1}"; echo; } | sed 's/\\,/,/g'
    return 0
  fi
  CUDA_VISIBLE_DEVICES="$AB_DEVICE" "${cmd[@]}" > "$WORK/train-$name.log" 2>&1
  rc=$?
  echo "--- arm $name exit $rc at $(date +%T) ---"
  grep -E "^epoch|eval step|Traceback|Error" "$WORK/train-$name.log" | tail -n 4
  return $rc
}

if [ "$DRY" = 0 ]; then
  missing=0
  for f in "$GARDEN/tokenizer.json" "$GARDEN/garden.json"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; missing=1; }
  done
  ls "$GARDEN"/shard_*.npy >/dev/null 2>&1 || { echo "no shards in $GARDEN" >&2; missing=1; }
  ls "$GARDEN"/holdout/shard_*.npy >/dev/null 2>&1 || { echo "no holdout shards in $GARDEN/holdout" >&2; missing=1; }
  [ $missing = 0 ] || exit 1
  mkdir -p "$WORK"
fi

for name in "${NAMES[@]}"; do
  run_arm "$name"
  echo
done

if [ "$DRY" = 0 ]; then
  echo "=== A/B summary $(date +%T) ==="
  for name in "${NAMES[@]}"; do
    printf '%s: ' "$name"
    grep -E "^epoch" "$WORK/train-$name.log" 2>/dev/null | tail -n 1 || echo "no epoch line"
  done
fi
