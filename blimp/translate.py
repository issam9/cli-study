import argparse
import os
import shutil

import ctranslate2
import datasets
import sentencepiece as spm
import torch
from tqdm import tqdm

from config import BLIMP_UIDS, LANGUAGES


class NLLBTranslator:
    def __init__(self, model_dir: str, spm_model: str, device: str = "cuda"):
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(spm_model)
        self.translator = ctranslate2.Translator(model_dir, device=device)

    def translate_batch(self, sentences, target_lang: str, source_lang: str = "eng_Latn"):
        source_sentences = [sent.strip() for sent in sentences]
        target_prefix = [[target_lang]] * len(source_sentences)
        subworded = self.tokenizer.encode_as_pieces(source_sentences)
        subworded = [[source_lang] + sent + ["</s>"] for sent in subworded]

        results = self.translator.translate_batch(
            subworded,
            beam_size=4,
            target_prefix=target_prefix,
            max_decoding_length=124,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
            length_penalty=1.0,
        )
        hypotheses = [res.hypotheses[0] for res in results]
        for hyp in hypotheses:
            if target_lang in hyp:
                hyp.remove(target_lang)
        return self.tokenizer.decode(hypotheses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="nllb-3.3b-ct2")
    parser.add_argument("--spm-model", default="flores200_sacrebleu_tokenizer_spm.model")
    parser.add_argument("--output-dir", default="data/analysis_data/blimp_nllb_3b")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    translator = NLLBTranslator(args.model_dir, args.spm_model, device=device)

    save_path = args.output_dir
    temp_save_path = f"{save_path}_temp"

    if os.path.exists(save_path):
        dataset_dict = datasets.load_from_disk(save_path)
    else:
        dataset_dict = datasets.DatasetDict()

    for cat in tqdm(BLIMP_UIDS, desc="Categories"):
        ds = dataset_dict[cat] if cat in dataset_dict else datasets.load_dataset("nyu-mll/blimp", cat)["train"]
        needs_update = False

        for lang_name, meta in LANGUAGES.items():
            col_name = f"{lang_name}_translation"
            if col_name in ds.column_names:
                continue
            needs_update = True
            target_code = meta["nllb"]
            ds = ds.map(
                lambda x, tc=target_code, cn=col_name: {cn: translator.translate_batch(x["sentence_good"], tc)},
                batched=True,
                batch_size=args.batch_size,
                desc=f"{cat} -> {lang_name}",
            )
            dataset_dict[cat] = ds

        if needs_update:
            dataset_dict.save_to_disk(temp_save_path)
            if os.path.exists(save_path):
                shutil.rmtree(save_path)
            shutil.move(temp_save_path, save_path)


if __name__ == "__main__":
    main()
