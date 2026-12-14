import argparse
import multiprocessing as mp
import os
import re
import time

import fasttext
import fugashi
import numpy as np
import pandas as pd
from datasets import load_dataset
from lingua import Language, LanguageDetectorBuilder
from pythainlp.tokenize import word_tokenize as thai_word_tokenize
from tqdm import tqdm

from config import ALL_LANGUAGES

LINGUA_LANGUAGES = [
    Language.ENGLISH,    Language.SPANISH,    Language.GERMAN,
    Language.TURKISH,    Language.POLISH,     Language.FRENCH,
    Language.FINNISH,    Language.VIETNAMESE, Language.INDONESIAN,
    Language.GREEK,      Language.KOREAN,     Language.JAPANESE,
    Language.THAI,       Language.RUSSIAN,    Language.ARABIC,
    Language.HINDI,
]

SCRIPT_RANGES = [
    ("el", re.compile(r"[\u0370-\u03ff]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("ko", re.compile(r"[\uac00-\ud7a3]")),
    ("th", re.compile(r"[\u0e00-\u0e7f]")),
    ("cjk", re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")),
    ("hi", re.compile(r"[\u0900-\u097f]")),
    ("he", re.compile(r"[\u0590-\u05ff]")),
    ("ka", re.compile(r"[\u10a0-\u10ff]")),
]

WORD_CLEAN_RE = re.compile(r"^[\d\W_]+$")

_ft_model = None
_lingua_detector = None
_token_cache = {}
_ja_tagger = None


def script_of_token(token: str, dominant_iso: str):
    for iso, pattern in SCRIPT_RANGES:
        if pattern.search(token):
            if iso == "cjk":
                return dominant_iso if dominant_iso in ("ja", "ko") else "ja"
            return iso
    return None


def _worker_init(model_path: str):
    global _ft_model, _lingua_detector, _token_cache, _ja_tagger

    import fasttext.FastText
    fasttext.FastText.eprint = lambda *args, **kwargs: None

    _ft_model = fasttext.load_model(model_path)
    _lingua_detector = (
        LanguageDetectorBuilder
        .from_languages(*LINGUA_LANGUAGES)
        .with_minimum_relative_distance(0.25)
        .build()
    )
    _token_cache = {}

    try:
        _ja_tagger = fugashi.Tagger()
    except Exception:
        _ja_tagger = None


def lingua_lang_to_iso(lang) -> str:
    if lang is None:
        return "unknown"
    return lang.iso_code_639_1.name.lower()


def extract_cmi_tokens(sentence: str, dominant_iso: str) -> list:
    if dominant_iso == "ja" and _ja_tagger is not None:
        raw_tokens = [w.surface.strip() for w in _ja_tagger(sentence)]
    elif dominant_iso == "th":
        raw_tokens = [t.strip() for t in thai_word_tokenize(sentence, engine="newmm")]
    else:
        raw_tokens = sentence.split()
    return [t for t in raw_tokens if t and not WORD_CLEAN_RE.match(t)]


def calculate_cmi_batch(
    sentences: list,
    dominant_iso: str,
    min_token_chars: int,
    lingua_conf_threshold: float,
) -> list:
    uncached_tokens = set()
    sentence_classified = []

    for sentence in sentences:
        tokens = extract_cmi_tokens(sentence, dominant_iso)
        classified = [(tok, script_of_token(tok, dominant_iso)) for tok in tokens]
        sentence_classified.append(classified)

        for token, script_iso in classified:
            if script_iso is None and len(token) >= min_token_chars:
                if (token, dominant_iso) not in _token_cache:
                    uncached_tokens.add(token)

    if uncached_tokens:
        token_list = list(uncached_tokens)
        bulk_results = _lingua_detector.compute_language_confidence_values_in_parallel(token_list)
        for token, conf_list in zip(token_list, bulk_results):
            top = conf_list[0] if conf_list else None
            if top is not None and top.value >= lingua_conf_threshold:
                iso = lingua_lang_to_iso(top.language)
            else:
                iso = dominant_iso
            _token_cache[(token, dominant_iso)] = iso

    cmis = []
    for classified in sentence_classified:
        if len(classified) < 3:
            cmis.append(0.0)
            continue
        counts = {}
        for token, script_iso in classified:
            if script_iso is not None:
                lang = script_iso
            elif len(token) < min_token_chars:
                lang = dominant_iso
            else:
                lang = _token_cache.get((token, dominant_iso), dominant_iso)
            counts[lang] = counts.get(lang, 0) + 1
        max_wi = max(counts.values())
        cmis.append(100.0 * (1.0 - max_wi / len(classified)))
    return cmis


def is_lid_pure(text: str, target_iso: str, lid_conf: float) -> bool:
    clean_text = text.replace("\r", " ").replace("\n", " ").strip()
    labels, probs = _ft_model.predict(clean_text, k=1)
    return labels[0].replace("__label__", "") == target_iso and float(probs[0]) > lid_conf


def load_lang_stream(lang_name: str, nllb_code: str):
    if lang_name == "english":
        return load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    return load_dataset("HuggingFaceFW/fineweb-v2", name=nllb_code, split="train", streaming=True)


def flush_batch(pending_lines, ft_iso, f_out, collected_cmi, pbar, cfg):
    if not pending_lines or len(collected_cmi) >= cfg["target_lines"]:
        return
    cmis = calculate_cmi_batch(
        pending_lines, ft_iso, cfg["min_token_chars"], cfg["lingua_conf_threshold"]
    )
    for sentence, cmi in zip(pending_lines, cmis):
        if len(collected_cmi) >= cfg["target_lines"]:
            break
        if cmi <= cfg["cmi_threshold"]:
            f_out.write(sentence + "\n")
            collected_cmi.append(cmi)
            pbar.update(1)


def process_language(args) -> dict:
    lang_name, meta, worker_slot, cfg = args
    nllb_code, ft_iso = meta["nllb"], meta["iso"]
    os.makedirs(cfg["output_dir"], exist_ok=True)

    ds = load_lang_stream(lang_name, nllb_code)
    collected_cmi = []
    total_scanned = 0
    pending_lines = []
    skipped_shards = 0
    out_path = os.path.join(cfg["output_dir"], f"{ft_iso}.txt")

    with (
        open(out_path, "w", encoding="utf-8") as f_out,
        tqdm(total=cfg["target_lines"], desc=lang_name, position=worker_slot, leave=True) as pbar,
    ):
        for doc in ds:
            try:
                lines = doc["text"].split("\n")
            except (UnicodeDecodeError, UnicodeError):
                skipped_shards += 1
                continue

            for raw_line in lines:
                line = raw_line.strip()
                if len(line) < cfg["min_len"]:
                    continue
                total_scanned += 1

                if not is_lid_pure(line, ft_iso, cfg["lid_conf"]):
                    continue

                pending_lines.append(line)
                if len(pending_lines) >= cfg["batch_size"]:
                    flush_batch(pending_lines, ft_iso, f_out, collected_cmi, pbar, cfg)
                    pending_lines = []

                if len(collected_cmi) >= cfg["target_lines"]:
                    break
            if len(collected_cmi) >= cfg["target_lines"]:
                break

        flush_batch(pending_lines, ft_iso, f_out, collected_cmi, pbar, cfg)

    removed_pct = 100.0 * (total_scanned - len(collected_cmi)) / max(total_scanned, 1)
    return {
        "language": lang_name,
        "target_iso": ft_iso,
        "sentences_kept": len(collected_cmi),
        "total_scanned": total_scanned,
        "removal_pct": round(removed_pct, 4),
        "avg_cmi": round(float(np.mean(collected_cmi)) if collected_cmi else 0.0, 6),
        "std_cmi": round(float(np.std(collected_cmi)) if collected_cmi else 0.0, 6),
        "skipped_shards": skipped_shards,
        "out_path": out_path,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lid-model", default="lid.176.bin")
    parser.add_argument("--output-dir", default="data/fineweb")
    parser.add_argument("--languages", default=None, help="Comma-separated language names (default: all 15 L1s + english)")
    parser.add_argument("--target-lines", type=int, default=64_000_000)
    parser.add_argument("--cmi-threshold", type=float, default=5.0)
    parser.add_argument("--min-len", type=int, default=15)
    parser.add_argument("--lid-conf", type=float, default=0.7)
    parser.add_argument("--min-token-chars", type=int, default=4)
    parser.add_argument("--lingua-conf-threshold", type=float, default=0.60)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    selected = {k: ALL_LANGUAGES[k] for k in args.languages.split(",")} if args.languages else ALL_LANGUAGES
    os.makedirs(args.output_dir, exist_ok=True)

    for lang_name, meta in selected.items():
        load_lang_stream(lang_name, meta["nllb"])
        time.sleep(0.3)

    cfg = {
        "output_dir": args.output_dir,
        "target_lines": args.target_lines,
        "cmi_threshold": args.cmi_threshold,
        "min_len": args.min_len,
        "lid_conf": args.lid_conf,
        "min_token_chars": args.min_token_chars,
        "lingua_conf_threshold": args.lingua_conf_threshold,
        "batch_size": args.batch_size,
    }

    num_workers = min(len(selected), mp.cpu_count())
    worker_args = [
        (lang_name, meta, i % num_workers, cfg)
        for i, (lang_name, meta) in enumerate(selected.items())
    ]

    with mp.Pool(processes=num_workers, initializer=_worker_init, initargs=(args.lid_model,)) as pool:
        summaries = pool.map(process_language, worker_args)

    summary_cols = [
        "language", "target_iso", "sentences_kept", "total_scanned",
        "removal_pct", "avg_cmi", "std_cmi", "skipped_shards",
    ]
    df_summary = pd.DataFrame(summaries)[summary_cols]
    summary_path = os.path.join(args.output_dir, "language_summary.csv")
    df_summary.to_csv(summary_path, index=False, encoding="utf-8")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
