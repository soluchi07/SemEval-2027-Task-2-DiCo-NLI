#!/bin/bash
# Baselines: fine-tune on the FULL training set, evaluate on the official dev set
# (and, optionally, on a test set once you have one).
#
# Usage:
#   ./run_baselines.sh                         # all tracks, default models/hyperparameters
#   ./run_baselines.sh -t 1,4                  # only tracks 1 and 4
#   ./run_baselines.sh -t 1 -m answerdotai/ModernBERT-base
#   ./run_baselines.sh -t 2,3 -M xlm-roberta-base -L 128 -s 43
#   ./run_baselines.sh -t 1 -r 2e-5 -b 16 -e 4 -w 1e-3 -o 0.2 -p 0.06
#   ./run_baselines.sh -T "../data/test/test_track{T}.csv"   # also write test predictions
#
# Flags:  -t tracks   -m model(track 1)  -M model(tracks 2-4)  -s seed
#         -l maxlen(track 1)  -L maxlen(tracks 2-4)
#         -r lr  -b batch  -e epochs  -w weight decay  -o dropout  -p warmup
#         -T test CSV path template ({T} = track number)
# Every setting can also be given as an env var (e.g. SEED=43 ./run_baselines.sh).
set -e
cd "$(dirname "$0")"
mkdir -p results logs

# ---- defaults (override with flags or env vars) -----------------------------
TRACKS=${TRACKS:-1,2,3,4}
SEED=${SEED:-42}
MODEL_EN=${MODEL_EN:-answerdotai/ModernBERT-large} # track 1
MODEL_MULTI=${MODEL_MULTI:-jhu-clsp/mmBERT-base}   # tracks 2-4
MAXLEN_EN=${MAXLEN_EN:-64}
MAXLEN_MULTI=${MAXLEN_MULTI:-96}
BATCH_SIZE=${BATCH_SIZE:-32} # best: 8                  # lower this if ModernBERT-large runs out of memory
LR=${LR:-5e-5} # best: 2e-05
EPOCHS=${EPOCHS:-5} # best: 9
WD=${WD:-1e-2} # best: 8e-06
DROPOUT=${DROPOUT:-0.1} # best: 0.1
WARMUP=${WARMUP:-0.1} # best: 0.03
TEST_TEMPLATE=${TEST_TEMPLATE:-}     # e.g. "../final_data/test/dico_nli_test_track{T}_participant_unlabeled.csv"
DATA=${DATA:-../final_data}

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
while getopts "t:s:m:M:l:L:r:b:e:w:o:p:T:h" o; do
  case $o in
    t) TRACKS=$OPTARG ;;        # comma-separated, e.g. 1,3
    s) SEED=$OPTARG ;;
    m) MODEL_EN=$OPTARG ;;      # model for track 1
    M) MODEL_MULTI=$OPTARG ;;   # model for tracks 2-4
    l) MAXLEN_EN=$OPTARG ;;
    L) MAXLEN_MULTI=$OPTARG ;;
    r) LR=$OPTARG ;;            # learning rate, e.g. 2e-5
    b) BATCH_SIZE=$OPTARG ;;    # multiple of 8, 8-64
    e) EPOCHS=$OPTARG ;;        # 1-10
    w) WD=$OPTARG ;;            # weight decay, e.g. 1e-2
    o) DROPOUT=$OPTARG ;;       # 0.0-0.5
    p) WARMUP=$OPTARG ;;        # warmup fraction, 0.0-0.1
    T) TEST_TEMPLATE=$OPTARG ;;
    *) usage ;;
  esac
done

run() {
  local MODEL=$1 TRACK=$2 MAXLEN=$3
  local NAME=$(basename "$MODEL")_t${TRACK}_s${SEED}
  local TEST_ARGS="--no-do_test"
  if [ -n "$TEST_TEMPLATE" ]; then
    TEST_ARGS="--do_test --test_path ${TEST_TEMPLATE//\{T\}/$TRACK}"
  fi
  echo ">> $NAME"
  python -u main.py \
    --model_path "$MODEL" --tokenizer_path "$MODEL" \
    --do_train --train_path "$DATA/train/dico_nli_train_track${TRACK}_participant_labeled.csv" \
    --do_dev   --dev_path   "$DATA/dev/dico_nli_dev_track${TRACK}_participant_labeled.csv" \
    $TEST_ARGS \
    --seed "$SEED" --dropout "$DROPOUT" --warmup_pcrt "$WARMUP" \
    --lr "$LR" --batch_size "$BATCH_SIZE" --wd "$WD" --num_epochs "$EPOCHS" \
    --max_length "$MAXLEN" --no-is_optuna_trial \
    --results_dir "results/$NAME" \
    --reference_path "$DATA/dev/dico_nli_dev_track${TRACK}_reference.csv" \
    > "logs/$NAME.log" 2>&1
}

IFS=',' read -ra TRACK_LIST <<< "$TRACKS"
for TRACK in "${TRACK_LIST[@]}"; do
  if [ "$TRACK" = 1 ]; then MODEL=$MODEL_EN; MAXLEN=$MAXLEN_EN; else MODEL=$MODEL_MULTI; MAXLEN=$MAXLEN_MULTI; fi
  run "$MODEL" "$TRACK" "$MAXLEN"
done