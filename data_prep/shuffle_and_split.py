import argparse
import os
import random


def create_splits(
    lines: list,
    output_prefix: str,
    train_tokens: int,
    eval_tokens: int,
    test_tokens: int,
):
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)

    train_file = f"{output_prefix}_train.txt"
    eval_file = f"{output_prefix}_eval.txt"
    test_file = f"{output_prefix}_test.txt"

    train_count = 0
    eval_count = 0
    test_count = 0
    current_split = "train"

    with open(train_file, "w", encoding="utf-8") as train_f, \
         open(eval_file, "w", encoding="utf-8") as eval_f, \
         open(test_file, "w", encoding="utf-8") as test_f:
        for line in lines:
            tokens_in_line = len(line.split())
            if current_split == "train" and train_count + tokens_in_line <= train_tokens:
                train_f.write(line + "\n")
                train_count += tokens_in_line
            elif current_split == "train":
                current_split = "eval"
                eval_f.write(line + "\n")
                eval_count += tokens_in_line
            elif current_split == "eval" and eval_count + tokens_in_line <= eval_tokens:
                eval_f.write(line + "\n")
                eval_count += tokens_in_line
            elif current_split == "eval":
                current_split = "test"
                test_f.write(line + "\n")
                test_count += tokens_in_line
            elif current_split == "test" and test_count + tokens_in_line <= test_tokens:
                test_f.write(line + "\n")
                test_count += tokens_in_line
            else:
                break

    print(f"Train: {train_count:,} -> {train_file}")
    print(f"Eval:  {eval_count:,} -> {eval_file}")
    print(f"Test:  {test_count:,} -> {test_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--train-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--eval-tokens", type=int, default=1_000_000)
    parser.add_argument("--test-tokens", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    with open(args.input_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    random.seed(args.seed)
    random.shuffle(lines)
    create_splits(lines, args.output_prefix, args.train_tokens, args.eval_tokens, args.test_tokens)


if __name__ == "__main__":
    main()
