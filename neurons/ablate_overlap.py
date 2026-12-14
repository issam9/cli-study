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
from neurons.hooks import COMPONENTS, apply_component_ablation_hooks, remove_hooks


def create_overlap_ablation_masks(
    primed_mask_dir: str,
    unprimed_mask_dir: str,
    category: str,
    seed: int,
    target_layer: int = None,
    max_ablate_total: int = None,
):
    np.random.seed(seed)
    ablate_intersect = {}
    ablate_unique = {}
    ablate_random = {}
    total_ablated = {}

    for comp in COMPONENTS:
        mask_primed = np.load(os.path.join(primed_mask_dir, f"{category}_{comp}.npy")).astype(bool)
        mask_unprimed = np.load(os.path.join(unprimed_mask_dir, f"{category}_{comp}.npy")).astype(bool)

        intersecting = mask_primed & mask_unprimed
        unique_primed = mask_primed & (~mask_unprimed)
        background = ~(mask_primed | mask_unprimed)

        num_layers, hidden_dim = mask_primed.shape
        layer_mask = np.ones(num_layers, dtype=bool)
        if target_layer is not None:
            layer_mask[:] = False
            layer_mask[target_layer] = True

        lm = layer_mask[:, None]
        valid_intersect = np.argwhere(intersecting & lm)
        valid_unique = np.argwhere(unique_primed & lm)
        valid_background = np.argwhere(background & lm)

        n_overlap = min(len(valid_intersect), len(valid_unique))
        if max_ablate_total is not None:
            n_overlap = min(n_overlap, max_ablate_total)

        comp_intersect = np.zeros((num_layers, hidden_dim), dtype=int)
        comp_unique = np.zeros((num_layers, hidden_dim), dtype=int)
        comp_random = np.zeros((num_layers, hidden_dim), dtype=int)

        if n_overlap > 0:
            idx_int = (
                np.random.choice(len(valid_intersect), n_overlap, replace=False)
                if max_ablate_total
                else np.arange(n_overlap)
            )
            sel = valid_intersect[idx_int]
            comp_intersect[sel[:, 0], sel[:, 1]] = 1

            idx_uniq = np.random.choice(len(valid_unique), n_overlap, replace=False)
            sel = valid_unique[idx_uniq]
            comp_unique[sel[:, 0], sel[:, 1]] = 1

            k_bg = min(n_overlap, len(valid_background))
            if k_bg > 0:
                idx_bg = np.random.choice(len(valid_background), k_bg, replace=False)
                sel = valid_background[idx_bg]
                comp_random[sel[:, 0], sel[:, 1]] = 1

        ablate_intersect[comp] = comp_intersect
        ablate_unique[comp] = comp_unique
        ablate_random[comp] = comp_random
        total_ablated[comp] = n_overlap

    return ablate_intersect, ablate_unique, ablate_random, total_ablated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-language", required=True)
    parser.add_argument("--condition", default="bilingual_0_const")
    parser.add_argument("--priming", default="translation", choices=["none", "translation"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--target-layer", type=int, default=None)
    parser.add_argument("--max-ablate", type=int, default=None)
    parser.add_argument("--mode", default="selectivity", choices=["selectivity", "magnitude"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "last-token"])
    parser.add_argument("--localize-range", default="100-100")
    parser.add_argument("--percentage", type=float, default=5.0)
    parser.add_argument("--num-units", default="None")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--blimp-dir", default="data/analysis_data/blimp_nllb_3b")
    parser.add_argument("--mask-root", default="outputs/neuron_localisation/blimp")
    parser.add_argument("--output-dir", default="outputs/ablation_overlap")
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

    if args.target_layer is not None:
        assert 0 <= args.target_layer < model.config.n_layer

    unprimed_mask_dir = os.path.join(
        args.mask_root,
        f"{model_name}_{args.pooling}_{args.mode}_{args.localize_range}_{args.percentage}_{args.num_units}",
    )
    primed_mask_dir = os.path.join(
        args.mask_root,
        f"{model_name}_{args.pooling}_primed_{args.mode}_{args.localize_range}_{args.percentage}_{args.num_units}",
    )

    max_length = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 256))
    results = {}

    for category in BLIMP_UIDS:
        dataset_path = os.path.join(args.blimp_dir, category)
        if not os.path.exists(dataset_path):
            continue

        dataset = datasets.load_from_disk(dataset_path)
        good_sents = [x["sentence_good"] for x in dataset]
        bad_sents = [x["sentence_bad"] for x in dataset]

        if args.priming == "translation":
            translations = [x[f"{args.model_language.lower()}_translation"] for x in dataset]
            good_batches = prepare_primed_batches(good_sents, translations, tokenizer, args.batch_size, device, max_length)
            bad_batches = prepare_primed_batches(bad_sents, translations, tokenizer, args.batch_size, device, max_length)
        else:
            good_batches = prepare_unprimed_batches(good_sents, tokenizer, args.batch_size, device, max_length)
            bad_batches = prepare_unprimed_batches(bad_sents, tokenizer, args.batch_size, device, max_length)

        ablate_intersect, _, _, total_ablated = create_overlap_ablation_masks(
            primed_mask_dir, unprimed_mask_dir, category, args.seed, args.target_layer, args.max_ablate
        )

        hooks = apply_component_ablation_hooks(model, ablate_intersect)
        acc_intersect = evaluate_accuracy(model, good_batches, bad_batches)
        remove_hooks(hooks)

        acc_unique_list = []
        acc_random_list = []
        for i in range(args.num_seeds):
            _, ablate_unique, ablate_random, _ = create_overlap_ablation_masks(
                primed_mask_dir, unprimed_mask_dir, category, args.seed + i, args.target_layer, args.max_ablate
            )
            hooks = apply_component_ablation_hooks(model, ablate_unique)
            acc_unique_list.append(evaluate_accuracy(model, good_batches, bad_batches))
            remove_hooks(hooks)

            hooks = apply_component_ablation_hooks(model, ablate_random)
            acc_random_list.append(evaluate_accuracy(model, good_batches, bad_batches))
            remove_hooks(hooks)

        results[category] = {
            "ablate_intersecting": acc_intersect,
            "ablate_unique_primed": acc_unique_list,
            "ablate_random": acc_random_list,
            "total_ablated_per_component": total_ablated,
            "target_layer": args.target_layer if args.target_layer is not None else "all",
            "seeds_used": [args.seed + i for i in range(args.num_seeds)],
        }
        print(
            f"[{category}] Overlap: {acc_intersect:.4f} | "
            f"Unique: {np.mean(acc_unique_list):.4f} | Random: {np.mean(acc_random_list):.4f}"
        )

    layer_str = f"_layer{args.target_layer}" if args.target_layer is not None else "_all_layers"
    ablate_str = f"_max{args.max_ablate}" if args.max_ablate is not None else "_maxALL"
    priming_str = "_primed" if args.priming == "translation" else ""

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir,
        f"{model_name}{priming_str}_{args.pooling}{layer_str}{ablate_str}_{args.mode}_seed{args.seed}.json",
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
