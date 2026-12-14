#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <l1_iso> <monolingual|bilingual|random> [switch_step]"
    exit 1
fi

L1="$1"
CONDITION="$2"
SWITCH_STEP="${3:-64000}"
L2="en"
LANG_PAIR="${L1}_${L2}"

mkdir -p logs

if [ "$CONDITION" = "random" ]; then
    OUTPUT_DIR="models/gpt2_${LANG_PAIR}_random"
    python3 pretraining/run_language_modeling.py \
        --tokenizer_name "tokenizers/hf/hf_${LANG_PAIR}" \
        --config_name pretraining/gpt2_config.json \
        --training_condition random \
        --seed 123 \
        --output_dir "$OUTPUT_DIR" > "logs/init_random_${LANG_PAIR}.log" 2>&1
    exit 0
fi

if [ "$CONDITION" = "bilingual" ]; then
    OUTPUT_DIR="models/gpt2_${LANG_PAIR}_bilingual_${SWITCH_STEP}_const"
    L1_TRAIN_FILE="data/datasets_split/${LANG_PAIR}/${L1}_train.txt"
    LOG_FILE="logs/train_bilingual_${LANG_PAIR}_${SWITCH_STEP}.log"
elif [ "$CONDITION" = "monolingual" ]; then
    OUTPUT_DIR="models/gpt2_${LANG_PAIR}_monolingual_const"
    L1_TRAIN_FILE="data/datasets_split/${LANG_PAIR}/${L2}_train.txt"
    LOG_FILE="logs/train_monolingual_${LANG_PAIR}.log"
else
    echo "Unknown condition: $CONDITION (expected monolingual, bilingual, or random)"
    exit 1
fi

python3 pretraining/run_language_modeling.py \
    --tokenizer_name "tokenizers/hf/hf_${LANG_PAIR}" \
    --config_name pretraining/gpt2_config.json \
    --do_train \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 64 \
    --evaluation_strategy steps \
    --eval_steps 1000 \
    --max_steps 64000 \
    --lr_scheduler_type constant \
    --warmup_steps 5000 \
    --learning_rate 0.0001 \
    --adam_epsilon 1e-6 \
    --weight_decay 0.01 \
    --l1_train_file "$L1_TRAIN_FILE" \
    --l2_train_file "data/datasets_split/${LANG_PAIR}/${L2}_train.txt" \
    --eval_data_file "data/datasets_split/${LANG_PAIR}/${L2}_eval.txt" \
    --training_condition "$CONDITION" \
    --switch_step "$SWITCH_STEP" \
    --seed 123 \
    --output_dir "$OUTPUT_DIR" > "$LOG_FILE" 2>&1
