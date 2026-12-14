import argparse
import os
import random


def get_total_lines(filepath: str) -> int:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--languages", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--sample-size", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    random.seed(args.seed)
    lang_list = [lang.strip() for lang in args.languages.split(",")]
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    with open(args.output_file, "w", encoding="utf-8") as outfile:
        for lang in lang_list:
            input_path = os.path.join(args.input_dir, f"{lang}.txt")
            total_lines = get_total_lines(input_path)
            if total_lines < args.sample_size:
                raise ValueError(
                    f"Insufficient data in {lang}: requested {args.sample_size}, found {total_lines}."
                )

            target_indices = set(random.sample(range(total_lines), args.sample_size))
            with open(input_path, "r", encoding="utf-8", errors="ignore") as infile:
                for i, line in enumerate(infile):
                    if i in target_indices:
                        outfile.write(line)
            print(f"Sampled {args.sample_size:,} lines from {lang}")

    print(f"Saved joint corpus to {args.output_file}")


if __name__ == "__main__":
    main()
