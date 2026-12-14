# A Study of Crosslinguistic Influence in Language Models

Replication code for downloading and preparing FineWeb data, pretraining monolingual and bilingual Step of Exposure (SoE) GPT-2 models across 15 L1s (`es, el, ko, de, tr, pl, fr, ja, th, ru, fi, ar, vi, id, hi`) with English (`en`) as L2, and running BLiMP and neuron analyses.

## Environments

Two conda environments are used: one for data download and analysis (Python 3.10), and a standalone Python 3.7 environment for pretraining.

```bash
conda create -n analysis python=3.10 -y
conda activate analysis
pip install -r requirements.txt

conda create -n pretraining python=3.7 -y
conda activate pretraining
pip install -r pretraining/requirements.txt
```

## 1. Data Download & Preparation

Download FastText LID model (`lid.176.bin`), then download and filter FineWeb/FineWeb-2:

```bash
conda activate analysis
wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
python -m data_prep.download_fineweb
```

Train joint `L1-en` SentencePiece tokenizers, tokenize corpora, and split into 1B-token train / 1M eval / 1M test sets:

```bash
./scripts/prepare_data.sh
# Or for specific L1s:
./scripts/prepare_data.sh es de
```

## 2. Pretraining

Run in the standalone Python 3.7 environment:

```bash
conda activate pretraining

# Monolingual L2 baseline (64k steps on English with L1-en tokenizer)
./scripts/pretrain.sh es monolingual

# Bilingual SOE models (switch_step in 0, 16000, 32000, 48000)
./scripts/pretrain.sh es bilingual 0
./scripts/pretrain.sh es bilingual 16000
./scripts/pretrain.sh es bilingual 32000
./scripts/pretrain.sh es bilingual 48000

# Randomly initialized baseline (used in neuron localization)
./scripts/pretrain.sh es random
```

## 3. BLiMP Evaluation

Convert `facebook/nllb-200-3.3B` to CTranslate2 and download the FLORES-200 SentencePiece model, then translate BLiMP primes:

```bash
conda activate analysis
ct2-transformers-converter --model facebook/nllb-200-3.3B --output_dir nllb-3.3b-ct2
wget https://s3.amazonaws.com/models.huggingface.co/bert/facebook/nllb-200-3.3B/sentencepiece.bpe.model -O flores200_sacrebleu_tokenizer_spm.model

python -m blimp.translate
```

Run BLiMP evaluation (`none` and `translation` priming):

```bash
./scripts/run_blimp.sh
# Or for specific L1s:
./scripts/run_blimp.sh spanish german
```

## 4. Neuron Analysis

Run neuron localization (`mean` pooling, unprimed + primed, across monolingual, bilingual SOE, and random baselines), component ablation (all / attention / MLP), and primed-unprimed overlap ablation:

```bash
conda activate analysis
./scripts/run_neurons.sh
# Or for specific L1s:
./scripts/run_neurons.sh spanish german
```
