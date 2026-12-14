import argparse
from pathlib import Path

import sentencepiece as spm
from transformers import AlbertTokenizer


def convert_to_hf(spm_model_path: str, output_dir: str, multiple_of: int = 2048):
    tokenizer = AlbertTokenizer.from_pretrained(
        spm_model_path, do_lower_case=False, keep_accents=True
    )
    remainder = len(tokenizer) % multiple_of
    n_to_add = (multiple_of - remainder) if remainder != 0 else 0
    if n_to_add > 0:
        special_tokens = [f"[XXXXX{i}]" for i in range(n_to_add)]
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    tokenizer.save_pretrained(output_dir)
    print(f"Saved HF tokenizer to {output_dir} (vocab_size={len(tokenizer)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-dir", default="tokenizers")
    parser.add_argument("--name", required=True)
    parser.add_argument("--vocab-size", type=int, default=50000)
    parser.add_argument("--sample-size", type=int, default=10_000_000)
    parser.add_argument("--multiple-of", type=int, default=2048)
    parser.add_argument("--num-threads", type=int, default=16)
    args = parser.parse_args()

    spm_dir = Path(args.output_dir) / "spm" / f"spm_{args.name}"
    spm_dir.mkdir(parents=True, exist_ok=True)
    spm_prefix = str(spm_dir / "spm")

    spm.SentencePieceTrainer.train(
        input=args.input_file,
        model_prefix=spm_prefix,
        vocab_size=args.vocab_size,
        input_sentence_size=args.sample_size,
        train_extremely_large_corpus=True,
        shuffle_input_sentence=True,
        num_threads=args.num_threads,
    )

    hf_dir = Path(args.output_dir) / "hf" / f"hf_{args.name}"
    hf_dir.mkdir(parents=True, exist_ok=True)
    convert_to_hf(f"{spm_prefix}.model", str(hf_dir), multiple_of=args.multiple_of)


if __name__ == "__main__":
    main()
