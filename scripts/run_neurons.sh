#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 0 ]; then
    LANGUAGES=("$@")
else
    LANGUAGES=(spanish greek korean german turkish polish french japanese thai russian finnish arabic vietnamese indonesian hindi)
fi

POOLING="mean"
LOCALIZE_CONDITIONS=(monolingual_const bilingual_0_const bilingual_16000_const bilingual_32000_const bilingual_48000_const random)
BILINGUAL_CONDITIONS=(bilingual_0_const bilingual_16000_const bilingual_32000_const bilingual_48000_const)

for lang in "${LANGUAGES[@]}"; do
    for condition in "${LOCALIZE_CONDITIONS[@]}"; do
        python -m neurons.localize \
            --model-language "$lang" \
            --condition "$condition" \
            --percentage 5 \
            --pooling "$POOLING" \
            --batch-size 256

        python -m neurons.localize \
            --model-language "$lang" \
            --condition "$condition" \
            --percentage 5 \
            --pooling "$POOLING" \
            --priming \
            --batch-size 64
    done

    for condition in "${BILINGUAL_CONDITIONS[@]}"; do
        python -m neurons.ablate_components \
            --model-language "$lang" \
            --condition "$condition" \
            --priming none \
            --pooling "$POOLING" \
            --batch-size 256

        python -m neurons.ablate_components \
            --model-language "$lang" \
            --condition "$condition" \
            --priming translation \
            --pooling "$POOLING" \
            --batch-size 64

        python -m neurons.ablate_overlap \
            --model-language "$lang" \
            --condition "$condition" \
            --priming translation \
            --pooling "$POOLING" \
            --batch-size 64
    done
done
