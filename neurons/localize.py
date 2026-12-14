import argparse
import os

import numpy as np
import torch
from datasets import load_from_disk
from scipy.stats import false_discovery_control, ttest_ind
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import BLIMP_UIDS, ISO_TO_LANG, LANG_TO_ISO
from neurons.hooks import COMPONENTS, register_plnd_hooks


class BlimpDataset(Dataset):
    def __init__(self, dirpath: str, lang_key: str = None):
        dataset = load_from_disk(dirpath)
        if lang_key:
            good_sents, bad_sents, translations = zip(
                *[(x["sentence_good"], x["sentence_bad"], x[lang_key]) for x in dataset]
            )
            self.translations = translations
        else:
            good_sents, bad_sents = zip(*[(x["sentence_good"], x["sentence_bad"]) for x in dataset])
            self.translations = None
        self.positive = good_sents
        self.negative = bad_sents

    def __getitem__(self, idx):
        if self.translations is not None:
            return self.positive[idx], self.negative[idx], self.translations[idx]
        return self.positive[idx], self.negative[idx]

    def __len__(self):
        return len(self.positive)


def extract_batch(model, input_ids, attention_mask, layer_reps, pooling: str, sentence_mask=None):
    n_layers = model.config.n_layer
    mask = (sentence_mask if sentence_mask is not None else attention_mask).bool()
    B, S = mask.shape
    b_idx = torch.arange(B, device=mask.device)

    if pooling not in ("mean", "sum"):
        has_valid = mask.any(dim=1)
        last_idx = (S - 1) - mask.flip(dims=[1]).int().argmax(dim=1)
        last_idx = torch.where(has_valid, last_idx, torch.full_like(last_idx, S - 1))
        layer_reps["_last_idx"] = last_idx
    else:
        layer_reps["_last_idx"] = None

    with torch.no_grad():
        _ = model(input_ids=input_ids, attention_mask=attention_mask)

    batch_activations = {comp: {} for comp in COMPONENTS}
    if pooling not in ("mean", "sum"):
        for layer_idx in range(n_layers):
            for comp in ("mlp", "v_proj", "o_proj"):
                batch_activations[comp][layer_idx] = layer_reps[comp][layer_idx][b_idx, last_idx].cpu().numpy()
            batch_activations["q_proj"][layer_idx] = layer_reps["q_proj_last"][layer_idx].cpu().numpy()
    else:
        has_valid = mask.any(dim=1, keepdim=True)
        mask_f = mask.unsqueeze(-1).float()
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        for comp in COMPONENTS:
            for layer_idx in range(n_layers):
                rep = layer_reps[comp][layer_idx]
                if pooling == "mean":
                    pooled = torch.where(has_valid, (rep * mask_f).sum(dim=1) / counts, rep.mean(dim=1))
                else:
                    pooled = torch.where(has_valid, (rep * mask_f).sum(dim=1), rep.sum(dim=1))
                batch_activations[comp][layer_idx] = pooled.cpu().numpy()

    return batch_activations


def extract_representations(loc_dataset, pooling, model, tokenizer, batch_size, device, priming, mode):
    dataloader = DataLoader(loc_dataset, batch_size=batch_size, num_workers=0)
    model.eval()
    model.to(device)

    n_layers = model.config.n_layer
    n_embd = model.config.n_embd
    n_inner = model.config.n_inner if model.config.n_inner is not None else 4 * n_embd
    comp_dims = {"mlp": n_inner, "q_proj": n_embd, "v_proj": n_embd, "o_proj": n_embd}

    final_reps = {
        "positive": {comp: np.zeros((len(loc_dataset.positive), n_layers, dim)) for comp, dim in comp_dims.items()},
        "negative": (
            {comp: np.zeros((len(loc_dataset.negative), n_layers, dim)) for comp, dim in comp_dims.items()}
            if mode == "selectivity"
            else {}
        ),
    }

    hooks, layer_reps = register_plnd_hooks(model)

    if priming:
        trans_lens = [len(ids) for ids in tokenizer(list(loc_dataset.translations), add_special_tokens=False)["input_ids"]]
        pos_lens = [len(ids) for ids in tokenizer(list(loc_dataset.positive), add_special_tokens=False)["input_ids"]]
        neg_lens = [len(ids) for ids in tokenizer(list(loc_dataset.negative), add_special_tokens=False)["input_ids"]]

    probe_ids = tokenizer("x")["input_ids"]
    probe_special = tokenizer.get_special_tokens_mask(probe_ids, already_has_special_tokens=True)
    n_prefix = 0
    for s in probe_special:
        if s != 1:
            break
        n_prefix += 1

    def get_special_mask(input_ids):
        sm = [tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True) for ids in input_ids.tolist()]
        return torch.tensor(sm, dtype=torch.bool, device=input_ids.device)

    def build_target_mask(t_lens, s_lens, attn_mask):
        mask = torch.zeros_like(attn_mask, dtype=torch.bool)
        for j, (tl, sl) in enumerate(zip(t_lens, s_lens)):
            start = tl + n_prefix
            mask[j, start : min(start + sl, mask.shape[1])] = True
        return mask & attn_mask.bool()

    def get_non_primed_mask(attn_mask, input_ids):
        mask = attn_mask.bool() & ~get_special_mask(input_ids)
        if n_prefix == 0:
            has_valid = mask.any(dim=1)
            first_valid = mask.int().argmax(dim=1)
            rows = torch.arange(mask.shape[0], device=mask.device)[has_valid]
            mask[rows, first_valid[has_valid]] = False
        return mask

    max_len = model.config.n_positions

    for batch_idx, batch_data in enumerate(dataloader):
        if priming:
            sents, non_words, translations = batch_data
        else:
            sents, non_words = batch_data[:2]
            translations = None

        start_idx = batch_idx * batch_size
        end_idx = start_idx + len(sents)

        if priming:
            combined = [f"{t} {s}" for t, s in zip(translations, sents)]
            sent_tokens = tokenizer(combined, padding=True, truncation=True, return_tensors="pt", max_length=max_len).to(device)
            p_mask = build_target_mask(trans_lens[start_idx:end_idx], pos_lens[start_idx:end_idx], sent_tokens["attention_mask"])
        else:
            sent_tokens = tokenizer(sents, padding=True, truncation=True, return_tensors="pt", max_length=max_len).to(device)
            p_mask = get_non_primed_mask(sent_tokens["attention_mask"], sent_tokens["input_ids"])

        layer_reps.clear()
        batch_pos = extract_batch(model, sent_tokens["input_ids"], sent_tokens["attention_mask"], layer_reps, pooling, p_mask)
        for comp in comp_dims:
            for layer_idx in range(n_layers):
                final_reps["positive"][comp][start_idx:end_idx, layer_idx] = batch_pos[comp][layer_idx]

        if mode == "selectivity":
            end_neg = start_idx + len(non_words)
            if priming:
                combined_neg = [f"{t} {s}" for t, s in zip(translations, non_words)]
                neg_tokens = tokenizer(combined_neg, padding=True, truncation=True, return_tensors="pt", max_length=max_len).to(device)
                n_mask = build_target_mask(trans_lens[start_idx:end_neg], neg_lens[start_idx:end_neg], neg_tokens["attention_mask"])
            else:
                neg_tokens = tokenizer(non_words, padding=True, truncation=True, return_tensors="pt", max_length=max_len).to(device)
                n_mask = get_non_primed_mask(neg_tokens["attention_mask"], neg_tokens["input_ids"])

            layer_reps.clear()
            batch_neg = extract_batch(model, neg_tokens["input_ids"], neg_tokens["attention_mask"], layer_reps, pooling, n_mask)
            for comp in comp_dims:
                for layer_idx in range(n_layers):
                    final_reps["negative"][comp][start_idx:end_neg, layer_idx] = batch_neg[comp][layer_idx]

    for hook in hooks:
        hook.remove()

    return final_reps


def is_topk(a, k=1):
    rix = np.argsort(-a.flatten())
    mask = np.zeros(a.size)
    mask[rix[:k]] = 1
    return mask.reshape(a.shape)


def is_bottomk(a, k=1):
    rix = np.argsort(a.flatten())
    mask = np.zeros(a.size)
    mask[rix[:k]] = 1
    return mask.reshape(a.shape)


def localize(
    model_id: str,
    pooling: str,
    mode: str,
    model,
    tokenizer,
    batch_size: int,
    seed: int,
    device,
    lang_code: str,
    blimp_dir: str,
    output_dir: str,
    percentage: float = None,
    num_units: int = None,
    localize_range: str = "100-100",
    priming: bool = False,
):
    lang_key = f"{ISO_TO_LANG[lang_code]}_translation" if priming else None
    range_start, range_end = map(int, localize_range.split("-"))
    prime_suffix = "_primed" if priming else ""
    save_path = os.path.join(
        output_dir,
        "blimp",
        f"{model_id}_{pooling}{prime_suffix}_{mode}_{localize_range}_{percentage}_{num_units}",
    )
    os.makedirs(save_path, exist_ok=True)

    n_layers = model.config.n_layer
    n_embd = model.config.n_embd
    n_inner = model.config.n_inner if model.config.n_inner is not None else 4 * n_embd
    comp_dims = {"mlp": n_inner, "q_proj": n_embd, "v_proj": n_embd, "o_proj": n_embd}

    for category in BLIMP_UIDS:
        cat_path = os.path.join(blimp_dir, category)
        if not os.path.isdir(cat_path):
            continue
        loc_dataset = BlimpDataset(cat_path, lang_key=lang_key)
        print(f"Localizing {model_id} | {category}")

        representations = extract_representations(
            loc_dataset, pooling, model, tokenizer, batch_size, device, priming, mode
        )

        for comp, dim in comp_dims.items():
            pos_actv = np.abs(representations["positive"][comp])
            if mode == "magnitude":
                metric_matrix = np.mean(pos_actv, axis=0)
                p_values_matrix = np.zeros((n_layers, dim))
            else:
                neg_actv = np.abs(representations["negative"][comp])
                stat, pval = ttest_ind(pos_actv, neg_actv, axis=0, equal_var=False)
                metric_matrix = np.nan_to_num(stat, nan=0.0)
                p_values_matrix = np.nan_to_num(pval, nan=1.0)

            np.random.seed(seed)
            comp_num_units = int((percentage / 100) * dim * n_layers) if percentage is not None else num_units

            if localize_range is not None and range_start < range_end:
                r_start_val = np.percentile(metric_matrix, range_start)
                r_end_val = np.percentile(metric_matrix, range_end)
                mask_range = (metric_matrix >= r_start_val) & (metric_matrix <= r_end_val)
                indices = np.arange(metric_matrix.size)[mask_range.flatten()]
                rand_indices = np.random.choice(indices, size=min(comp_num_units, len(indices)), replace=False)
                language_mask = np.zeros(metric_matrix.size)
                language_mask[rand_indices] = 1
                language_mask = language_mask.reshape(metric_matrix.shape)
            elif localize_range and range_start == range_end and int(range_start) == 0:
                language_mask = is_bottomk(metric_matrix, k=comp_num_units)
            else:
                language_mask = is_topk(metric_matrix, k=comp_num_units)

            np.save(os.path.join(save_path, f"{category}_{comp}.npy"), language_mask)
            if mode == "selectivity":
                adj_p = false_discovery_control(p_values_matrix.flatten()).reshape(p_values_matrix.shape)
                np.save(os.path.join(save_path, f"{category}_{comp}_pvalues.npy"), adj_p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-language", required=True)
    parser.add_argument("--condition", default="monolingual_const")
    parser.add_argument("--percentage", type=float, default=5.0)
    parser.add_argument("--num-units", type=int, default=None)
    parser.add_argument("--localize-range", default="100-100")
    parser.add_argument("--mode", default="selectivity", choices=["selectivity", "magnitude"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "last-token"])
    parser.add_argument("--priming", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--blimp-dir", default="data/analysis_data/blimp_nllb_3b")
    parser.add_argument("--output-dir", default="outputs/neuron_localisation")
    args = parser.parse_args()

    assert args.percentage or args.num_units, "Provide either --percentage or --num-units."

    lang_code = LANG_TO_ISO[args.model_language.lower()]
    model_name = f"gpt2_{lang_code}_en_{args.condition}"
    model_path = os.path.join(args.models_dir, model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    localize(
        model_id=model_name,
        pooling=args.pooling,
        mode=args.mode,
        model=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
        lang_code=lang_code,
        blimp_dir=args.blimp_dir,
        output_dir=args.output_dir,
        percentage=args.percentage,
        num_units=args.num_units,
        localize_range=args.localize_range,
        priming=args.priming,
    )


if __name__ == "__main__":
    main()
