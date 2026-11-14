#!/bin/bash
set -e
mkdir -p results logs

# model_id | tracks to run
run() {
  local MODEL=$1; local TRACK=$2; local SEED=$3; local MAXLEN=$4
  local NAME=$(basename "$MODEL")_t${TRACK}_s${SEED}
  python -u main.py \
    --model_path "$MODEL" --tokenizer_path "$MODEL" \
    --do_train --train_path "../final_data/train/dico_nli_train_track${TRACK}_participant_labeled.csv" \
    --do_dev   --dev_path   "../final_data/dev/dico_nli_dev_track${TRACK}_participant_labeled.csv" \
    --no-do_test \
    --seed "$SEED" --dropout 0.1 --warmup_pcrt 0.1 \
    --lr 5e-5 --batch_size 32 --wd 1e-2 --num_epochs 5 \
    --max_length "$MAXLEN" --no-is_optuna_trial \
    --results_dir "results/$NAME" \
    --reference_path "../final_data/dev/dico_nli_dev_track${TRACK}_reference.csv" \
    > "logs/$NAME.log" 2>&1
}

run jhu-clsp/mmBERT-base 4 42 96  

# for SEED in 42 43 44; do
#   run answerdotai/ModernBERT-base 1 $SEED 64          # English baseline
#   for TRACK in 1 2 3 4; do
#     run jhu-clsp/mmBERT-base $TRACK $SEED 96           # multilingual baseline
#   done
done