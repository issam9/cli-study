#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 0 ]; then
    LANGUAGES=("$@")
else
    LANGUAGES=(spanish greek korean german turkish polish french japanese thai russian finnish arabic vietnamese indonesian hindi)
fi

CONDITIONS=(monolingual_const bilingual_0_const bilingual_16000_const bilingual_32000_const bilingual_48000_const)

for lang in "${LANGUAGES[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
        python -m blimp.evaluate \
            --model-language "$lang" \
            --condition "$condition" \
            --priming none \
            --batch-size 128

        if [ "$condition" != "monolingual_const" ]; then
            python -m blimp.evaluate \
                --model-language "$lang" \
                --condition "$condition" \
                --priming translation \
                --batch-size 128
        fi
    done
done
