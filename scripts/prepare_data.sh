#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 0 ]; then
    LANGUAGES=("$@")
else
    LANGUAGES=(es el ko de tr pl fr ja th ru fi ar vi id hi)
fi

for lang in "${LANGUAGES[@]}"; do
    python -m data_prep.sample_lines \
        --input-dir data/fineweb \
        --languages "${lang},en" \
        --output-file "data/tokenizer_samples/${lang}_en.txt"

    python -m data_prep.train_tokenizer \
        --input-file "data/tokenizer_samples/${lang}_en.txt" \
        --output-dir tokenizers \
        --name "${lang}_en" \
        --vocab-size 50000

    python -m data_prep.tokenize_dataset \
        --tokenizer "tokenizers/hf/hf_${lang}_en" \
        --input-file data/fineweb/en.txt \
        --output-file "data/datasets_tokenized/${lang}_en/en_tokenized.txt" \
        --max-segments -1 \
        --max-seq-len 256

    python -m data_prep.tokenize_dataset \
        --tokenizer "tokenizers/hf/hf_${lang}_en" \
        --input-file "data/fineweb/${lang}.txt" \
        --output-file "data/datasets_tokenized/${lang}_en/${lang}_tokenized.txt" \
        --max-segments -1 \
        --max-seq-len 256

    python -m data_prep.shuffle_and_split \
        --input-file "data/datasets_tokenized/${lang}_en/en_tokenized.txt" \
        --output-prefix "data/datasets_split/${lang}_en/en"

    python -m data_prep.shuffle_and_split \
        --input-file "data/datasets_tokenized/${lang}_en/${lang}_tokenized.txt" \
        --output-prefix "data/datasets_split/${lang}_en/${lang}"
done
