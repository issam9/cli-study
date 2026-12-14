import argparse
import json
import os
import random
from collections import defaultdict

import datasets
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from blimp.scoring import score_sentences
from config import BLIMP_UIDS, LANG_TO_ISO


def compute(model, tokenizer, model_language: str, priming: str, batch_size: int, blimp_dir: str):
    results = {}
    phenom_results = defaultdict(list)
    detailed_results = []

    for category in BLIMP_UIDS:
        dataset = datasets.load_from_disk(os.path.join(blimp_dir, category))
        current_phenom = dataset[0]["linguistics_term"]

        good_sents = [x["sentence_good"] for x in dataset]
        bad_sents = [x["sentence_bad"] for x in dataset]
        translations = (
            [x[f"{model_language.lower()}_translation"] for x in dataset]
            if priming == "translation"
            else None
        )

        good_probs = score_sentences(model, tokenizer, good_sents, batch_size=batch_size, translations=translations)
        bad_probs = score_sentences(model, tokenizer, bad_sents, batch_size=batch_size, translations=translations)

        g_list = good_probs.tolist()
        b_list = bad_probs.tolist()
        correct_list = (good_probs > bad_probs).tolist()

        for i in range(len(good_sents)):
            detailed_results.append({
                "phenomenon": current_phenom,
                "uid": category,
                "sentence_good": good_sents[i],
                "sentence_bad": bad_sents[i],
                "translation": translations[i] if translations else None,
                "good_log_prob": g_list[i],
                "bad_log_prob": b_list[i],
                "is_correct": correct_list[i],
            })

        sub_acc = (good_probs > bad_probs).float().mean().item()
        results[category] = sub_acc
        phenom_results[current_phenom].append(sub_acc)

    summary = {
        "by_uid": results,
        "accuracy": sum(results.values()) / len(results),
        "by_phenomenon": {term: sum(acc) / len(acc) for term, acc in phenom_results.items()},
    }
    return summary, pd.DataFrame(detailed_results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-language", required=True)
    parser.add_argument("--condition", default="bilingual_0_const")
    parser.add_argument("--priming", default="none", choices=["none", "translation"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--blimp-dir", default="data/analysis_data/blimp_nllb_3b")
    parser.add_argument("--output-dir", default="outputs/blimp_nllb_3b")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang_code = LANG_TO_ISO[args.model_language.lower()]
    model_name = f"gpt2_{lang_code}_en_{args.condition}"
    model_path = os.path.join(args.models_dir, model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_path, truncation_side="left", keep_accents=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    model.eval()

    results, output_df = compute(
        model, tokenizer, args.model_language, args.priming, args.batch_size, args.blimp_dir
    )
    print(f"{model_name} ({args.priming}) accuracy: {results['accuracy']:.4f}")

    suffix = "_with_mt" if args.priming == "translation" else ""
    os.makedirs(args.output_dir, exist_ok=True)
    filepath = os.path.join(args.output_dir, f"{model_name}{suffix}.json")

    with open(filepath, "w") as f:
        json.dump(results, f)
    output_df.to_csv(filepath.replace(".json", ".csv"), index=False)
    print(f"Saved results to {filepath}")


if __name__ == "__main__":
    main()
