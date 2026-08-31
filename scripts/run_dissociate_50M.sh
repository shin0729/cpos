#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 <l1_lang: en|de|ru|ja> <hier_ratio: 0|50> <overlap: full|no|num1000> <gpu>"
}

if [[ $# -ne 4 ]]; then
  usage
  exit 2
fi

L1_LANG=$1
HIER_RATIO=$2
OVERLAP=$3
GPU=$4

case "$L1_LANG" in
  en|de|ru|ja) ;;
  *) usage; exit 2 ;;
esac

case "$HIER_RATIO" in
  0)
    MIX="hier_d1-0.000_lin_d0-1.000"
    ;;
  50)
    MIX="hier_d1-0.500_lin_d0-0.500"
    ;;
  *) usage; exit 2 ;;
esac

case "$OVERLAP" in
  full)
    OVERLAP_ARGS=(--overlap_rate 1.0)
    ;;
  no)
    OVERLAP_ARGS=(--overlap_rate 0.0)
    ;;
  num1000)
    OVERLAP_ARGS=(--overlap_num 1000)
    ;;
  *) usage; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PROJECT_ROOT"

L1_TRAIN="data/use/${L1_LANG}/l1/train_replace_${MIX}_50M.jsonl"
L1_DEV="data/use/${L1_LANG}/l1/dev_replace_${MIX}_5M.jsonl"
L2_TRAIN="data/use/en/l2/train_replace_hier_d1-0.000_lin_d0-1.000_50M.jsonl"
L2_DEV="data/use/en/l2/dev_replace_hier_d1-0.000_lin_d0-1.000_5M.jsonl"
L2_TEST="data/use/en/l2test/test_random_500K.jsonl"
CONFIG="config/config-cp_swap.json"

mkdir -p logs/train/dissociate
RUN_TIMESTAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/train/dissociate/en_from_${L1_LANG}_${HIER_RATIO}-${OVERLAP}_50M_${RUN_TIMESTAMP}.log"

python -m src.l2lm_gpt2.train_l2lm \
  --lang "$L1_LANG" \
  --l2_lang en \
  --l1_fp "$L1_TRAIN" \
  --l1_dev_fp "$L1_DEV" \
  --l2_fp "$L2_TRAIN" \
  --l2_dev_fp "$L2_DEV" \
  --l2_test_fp "$L2_TEST" \
  --config_fp "$CONFIG" \
  --vocab_strategy dissociate \
  "${OVERLAP_ARGS[@]}" \
  --gpu "$GPU" \
  2>&1 | tee "$LOG"
