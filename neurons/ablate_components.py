import argparse
import json
import os
import random

import datasets
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from blimp.scoring import evaluate_accuracy, prepare_primed_batches, prepare_unprimed_batches
from config import BLIMP_UIDS, LANG_TO_ISO
from neurons.hooks import ATTN_COMPONENTS, COMPONENTS, apply_component_ablation_hooks, remove_hooks


def load_component_masks(mask_dir: str, category: str):
    target_masks = {}
    background_masks = {}
    total_ablated = {}
    for comp in COMPONENTS:
        mask = np.load(os.path.join(mask_dir, f"{category}_{comp}.npy")).astype(bool)
        target_masks[comp] = mask.astype(int)
        background_masks[comp] = ~mask
        total_ablated[comp] = int(np.sum(mask))
    return target_masks, background_masks, total_ablated


def get_random_component_masks(background_masks, total_to_sample, seed, valid_indices_dict):
    np.random.seed(seed)
    random_masks = {}
    for comp, bg_mask in background_masks.items():
        n_sample = total_to_sample.get(comp, 0)
        valid_indices = valid_indices_dict[comp]
        if n_sample == 0 or len(valid_indices) == 0:
            random_masks[comp] = np.zeros_like(bg_mask, dtype=int)
            continue
        chosen = np.random.choice(valid_indices, n_sample, replace=False)
        flat = np.zeros(bg_mask.size, dtype=int)
        flat[chosen] = 1
        random_masks[comp] = flat.reshape(bg_mask.shape)
    return random_masks


def eval_with_controls(model, good_batches, bad_batches, target_masks, background_masks, counts, valid_idx, seed, num_seeds):
    hooks = apply_component_ablation_hooks(model, target_masks)
    target_acc = evaluate_accuracy(model, good_batches, bad_batches)
    remove_hooks(hooks)

    rand_runs = []
    for i in range(num_seeds):
        r_masks = get_random_component_masks(background_masks, counts, seed + i, valid_idx)
        hooks = apply_component_ablation_hooks(model, r_masks)
        rand_runs.append(evaluate_accuracy(model, good_batches, bad_batches))
        remove_hooks(hooks)

    return {
        "target_accuracy": target_acc,
        "random_accuracies": rand_runs,
        "random_mean": float(np.mean(rand_runs)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-language", required=True)
    parser.add_argument("--condition", default="bilingual_0_const")
    parser.add_argument("--priming", default="translation", choices=["none", "translation"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--mode", default="selectivity", choices=["selectivity", "magnitude"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "last-token"])
    parser.add_argument("--localize-range", default="100-100")
    parser.add_argument("--percentage", type=float, default=5.0)
    parser.add_argument("--num-units", default="None")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--blimp-dir", default="data/analysis_data/blimp_nllb_3b")
    parser.add_argument("--mask-root", default="outputs/neuron_localisation/blimp")
    parser.add_argument("--output-dir", default="outputs/ablation_components")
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

    prime_suffix = "_primed" if args.priming == "translation" else ""
    active_mask_dir = os.path.join(
        args.mask_root,
        f"{model_name}_{args.pooling}{prime_suffix}_{args.mode}_{args.localize_range}_{args.percentage}_{args.num_units}",
    )

    max_length = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 256))
    results = {}

    for category in BLIMP_UIDS:
        dataset_path = os.path.join(args.blimp_dir, category)
        if not os.path.exists(dataset_path):
            continue

        dataset = datasets.load_from_disk(dataset_path)
        target_masks, background_masks, total_ablated = load_component_masks(active_mask_dir, category)
        valid_idx = {comp: np.where(bg.ravel())[0] for comp, bg in background_masks.items()}

        good_sents = [x["sentence_good"] for x in dataset]
        bad_sents = [x["sentence_bad"] for x in dataset]
        if args.priming == "translation":
            translations = [x[f"{args.model_language.lower()}_translation"] for x in dataset]
            good_batches = prepare_primed_batches(good_sents, translations, tokenizer, args.batch_size, device, max_length)
            bad_batches = prepare_primed_batches(bad_sents, translations, tokenizer, args.batch_size, device, max_length)
        else:
            good_batches = prepare_unprimed_batches(good_sents, tokenizer, args.batch_size, device, max_length)
            bad_batches = prepare_unprimed_batches(bad_sents, tokenizer, args.batch_size, device, max_length)

        target_attn = {k: v for k, v in target_masks.items() if k in ATTN_COMPONENTS}
        target_mlp = {"mlp": target_masks["mlp"]}
        counts_attn = {k: (v if k in ATTN_COMPONENTS else 0) for k, v in total_ablated.items()}
        counts_mlp = {k: (v if k == "mlp" else 0) for k, v in total_ablated.items()}

        res_all = eval_with_controls(
            model, good_batches, bad_batches, target_masks, background_masks, total_ablated, valid_idx, args.seed, args.num_seeds
        )
        res_attn = eval_with_controls(
            model, good_batches, bad_batches, target_attn, background_masks, counts_attn, valid_idx, args.seed, args.num_seeds
        )
        res_mlp = eval_with_controls(
            model, good_batches, bad_batches, target_mlp, background_masks, counts_mlp, valid_idx, args.seed, args.num_seeds
        )

        results[category] = {
            "total_units_localized": total_ablated,
            "all_components": res_all,
            "attention_only": res_attn,
            "mlp_only": res_mlp,
        }
        print(
            f"[{category}] ALL: {res_all['target_accuracy']:.3f} (Ctrl: {res_all['random_mean']:.3f}) | "
            f"ATTN: {res_attn['target_accuracy']:.3f} (Ctrl: {res_attn['random_mean']:.3f}) | "
            f"MLP: {res_mlp['target_accuracy']:.3f} (Ctrl: {res_mlp['random_mean']:.3f})"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir,
        f"{model_name}{prime_suffix}_{args.mode}_{args.pooling}_component_split_seed{args.seed}.json",
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
