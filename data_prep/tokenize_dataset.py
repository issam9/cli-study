import argparse
import math
import os
import time

from transformers import AlbertTokenizerFast


def tokenize_file(
    input_path: str,
    output_path: str,
    tokenizer,
    max_seq_len: int,
    max_examples=math.inf,
    max_segments=math.inf,
    prepend_cls: bool = True,
    include_sep: bool = True,
    log_interval: int = 50000,
):
    if os.path.isfile(output_path):
        print(f"File already exists: {output_path}")
        return

    cls_id = [tokenizer.cls_token_id] if prepend_cls and tokenizer.cls_token_id is not None else []
    sep_id = [tokenizer.sep_token_id] if include_sep and tokenizer.sep_token_id is not None else []

    example_count = 0
    total_lines_processed = 0
    start_time = time.time()

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        def get_chunks(file_obj, chunk_size=50000):
            nonlocal total_lines_processed
            chunk = []
            for line in file_obj:
                line = line.strip()
                total_lines_processed += 1
                if line:
                    chunk.append(line)
                    if len(chunk) >= chunk_size:
                        yield chunk
                        chunk = []
                if total_lines_processed % log_interval == 0:
                    elapsed = time.time() - start_time
                    lps = total_lines_processed / max(elapsed, 1e-6)
                    print(
                        f"Processed {total_lines_processed:,} lines | "
                        f"Examples: {example_count:,} | {lps:.0f} lines/s"
                    )
            if chunk:
                yield chunk

        curr_example = list(cls_id)
        curr_n_segments = 0

        for text_chunk in get_chunks(infile):
            batch_output = tokenizer(
                text_chunk,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_len,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]

            output_buffer = []
            for tokens in batch_output:
                curr_example.extend(tokens)
                if sep_id:
                    curr_example.extend(sep_id)
                curr_n_segments += 1

                if len(curr_example) >= max_seq_len or curr_n_segments >= max_segments:
                    final_tokens = curr_example[:max_seq_len]
                    output_buffer.append(" ".join(map(str, final_tokens)))
                    curr_example = list(cls_id)
                    curr_n_segments = 0
                    example_count += 1

                    if example_count >= max_examples:
                        outfile.write("\n".join(output_buffer) + "\n")
                        print(f"Reached max_examples ({example_count:,}).")
                        return

            if output_buffer:
                outfile.write("\n".join(output_buffer) + "\n")

    print(f"Tokenized {example_count:,} examples -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--max-examples", type=int, default=-1)
    parser.add_argument("--max-segments", type=int, default=-1)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--prepend-cls", type=str, default="True")
    parser.add_argument("--include-sep", type=str, default="True")
    args = parser.parse_args()

    tokenizer = AlbertTokenizerFast.from_pretrained(args.tokenizer, keep_accents=True)
    max_examples = math.inf if args.max_examples == -1 else args.max_examples
    max_segments = math.inf if args.max_segments == -1 else args.max_segments
    max_seq_len = 999_999_999 if args.max_seq_len == -1 else args.max_seq_len

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    tokenize_file(
        args.input_file,
        args.output_file,
        tokenizer,
        max_seq_len,
        max_examples=max_examples,
        max_segments=max_segments,
        prepend_cls=args.prepend_cls.lower() == "true",
        include_sep=args.include_sep.lower() == "true",
    )


if __name__ == "__main__":
    main()
