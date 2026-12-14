import codecs
import os
from dataclasses import dataclass
from typing import Dict, List, Union

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data.dataset import IterableDataset
from tqdm import tqdm
from transformers import BatchEncoding, PreTrainedTokenizer


class BilingualIterableTextDataset(IterableDataset):
    class BilingualExampleIterator:
        def __init__(
            self,
            l1_file_path: str,
            l2_file_path: str,
            block_size: int,
            pad_token_id: int,
            sep_token_id: int,
            l1_ratio: int = 1,
            l2_ratio: int = 1,
        ):
            self.block_size = block_size
            self.pad_token_id = pad_token_id
            self.sep_token_id = sep_token_id
            self.l1_ratio = l1_ratio
            self.l2_ratio = l2_ratio

            self.cycle_position = 0
            self.cycle_length = l1_ratio + l2_ratio

            self.l1_file = codecs.open(l1_file_path, "rb", encoding="utf-8")
            self.l2_file = codecs.open(l2_file_path, "rb", encoding="utf-8")
            self.l1_exhausted = False
            self.l2_exhausted = False

        def __iter__(self):
            return self

        def __next__(self):
            if self.l1_exhausted and self.l2_exhausted:
                self._close_files()
                raise StopIteration

            use_l1 = self.cycle_position < self.l1_ratio
            example = None

            if use_l1 and not self.l1_exhausted:
                example = self._read_from_file(self.l1_file, "l1")
                if example is None:
                    self.l1_exhausted = True
                    if not self.l2_exhausted:
                        example = self._read_from_file(self.l2_file, "l2")
                        if example is None:
                            self.l2_exhausted = True
            elif not use_l1 and not self.l2_exhausted:
                example = self._read_from_file(self.l2_file, "l2")
                if example is None:
                    self.l2_exhausted = True
                    if not self.l1_exhausted:
                        example = self._read_from_file(self.l1_file, "l1")
                        if example is None:
                            self.l1_exhausted = True
            elif use_l1 and self.l1_exhausted and not self.l2_exhausted:
                example = self._read_from_file(self.l2_file, "l2")
                if example is None:
                    self.l2_exhausted = True
            elif not use_l1 and self.l2_exhausted and not self.l1_exhausted:
                example = self._read_from_file(self.l1_file, "l1")
                if example is None:
                    self.l1_exhausted = True

            self.cycle_position = (self.cycle_position + 1) % self.cycle_length

            if example is None:
                self._close_files()
                raise StopIteration

            return example

        def _read_from_file(self, file_handle, lang_name):
            if file_handle is None:
                return None
            try:
                example_string = file_handle.readline()
                while example_string == "\n":
                    example_string = file_handle.readline()
                if example_string == "":
                    return None
                example = [int(token_id) for token_id in example_string.strip().split()]
                if len(example) > self.block_size:
                    example = example[: self.block_size]
                return {"input_ids": torch.tensor(example, dtype=torch.long)}
            except Exception as e:
                print(f"Error reading from {lang_name} file: {e}")
                return None

        def _close_files(self):
            if self.l1_file is not None:
                self.l1_file.close()
                self.l1_file = None
            if self.l2_file is not None:
                self.l2_file.close()
                self.l2_file = None

    def __init__(
        self,
        l1_file_path: str,
        l2_file_path: str,
        block_size: int,
        pad_token_id: int,
        sep_token_id: int,
        l1_n_examples: int = -1,
        l2_n_examples: int = -1,
        l1_ratio: int = 1,
        l2_ratio: int = 1,
    ):
        super().__init__()
        assert os.path.isfile(l1_file_path), f"L1 file not found: {l1_file_path}"
        assert os.path.isfile(l2_file_path), f"L2 file not found: {l2_file_path}"

        self.l1_file_path = l1_file_path
        self.l2_file_path = l2_file_path
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.sep_token_id = sep_token_id
        self.l1_ratio = l1_ratio
        self.l2_ratio = l2_ratio

        self.l1_num_examples = l1_n_examples if l1_n_examples > 0 else self._count_examples(l1_file_path)
        self.l2_num_examples = l2_n_examples if l2_n_examples > 0 else self._count_examples(l2_file_path)
        self.num_examples = self.l1_num_examples + self.l2_num_examples

    def _count_examples(self, file_path: str) -> int:
        count = 0
        with codecs.open(file_path, "rb", encoding="utf-8") as infile:
            for line in tqdm(infile):
                if line.strip():
                    count += 1
        return count

    def __iter__(self):
        return self.BilingualExampleIterator(
            self.l1_file_path,
            self.l2_file_path,
            self.block_size,
            self.pad_token_id,
            self.sep_token_id,
            self.l1_ratio,
            self.l2_ratio,
        )

    def __len__(self):
        return self.num_examples


class IterableTextDataset(IterableDataset):
    class ExampleIterator:
        def __init__(self, file_path: str, block_size: int, pad_token_id: int, sep_token_id: int):
            self.block_size = block_size
            self.pad_token_id = pad_token_id
            self.sep_token_id = sep_token_id
            self.input_file = codecs.open(file_path, "rb", encoding="utf-8")

        def __iter__(self):
            return self

        def __next__(self):
            if self.input_file is None:
                raise StopIteration
            example_string = self.input_file.readline()
            while example_string == "\n":
                example_string = self.input_file.readline()
            if example_string == "":
                self.input_file.close()
                self.input_file = None
                raise StopIteration
            example = [int(token_id) for token_id in example_string.strip().split()]
            if len(example) > self.block_size:
                example = example[: self.block_size]
            return {"input_ids": torch.tensor(example, dtype=torch.long)}

    def __init__(
        self,
        file_path: str,
        block_size: int,
        pad_token_id: int,
        sep_token_id: int,
        n_examples: int = -1,
    ):
        super().__init__()
        assert os.path.isfile(file_path), f"Input file not found: {file_path}"
        self.input_filepath = file_path
        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.sep_token_id = sep_token_id

        if n_examples > 0:
            self.num_examples = n_examples
        else:
            count = 0
            with codecs.open(file_path, "rb", encoding="utf-8") as infile:
                for _ in tqdm(infile):
                    count += 1
            self.num_examples = count

    def __iter__(self):
        return self.ExampleIterator(
            self.input_filepath, self.block_size, self.pad_token_id, self.sep_token_id
        )

    def __len__(self):
        return self.num_examples


@dataclass
class DataCollatorForLanguageModeling:
    tokenizer: PreTrainedTokenizer

    def __call__(
        self, examples: List[Union[List[int], torch.Tensor, Dict[str, torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        if isinstance(examples[0], (dict, BatchEncoding)):
            examples = [e["input_ids"] for e in examples]
        batch = self._tensorize_batch(examples)
        inputs = batch
        labels = batch.clone().detach()
        if self.tokenizer.pad_token_id is not None:
            labels[labels == self.tokenizer.pad_token_id] = -100
        attention_mask = inputs != self.tokenizer.pad_token_id
        if self.tokenizer.pad_token_id is None:
            attention_mask = inputs != -1
            labels[labels == -1] = -100
            inputs[inputs == -1] = 1
        return {"input_ids": inputs, "attention_mask": attention_mask, "labels": labels}

    def _tensorize_batch(
        self, examples: List[Union[List[int], torch.Tensor, Dict[str, torch.Tensor]]]
    ) -> torch.Tensor:
        if isinstance(examples[0], (list, tuple)):
            examples = [torch.tensor(e, dtype=torch.long) for e in examples]
        length_of_first = examples[0].size(0)
        if all(x.size(0) == length_of_first for x in examples):
            return torch.stack(examples, dim=0)
        pad_val = -1 if self.tokenizer._pad_token is None else self.tokenizer.pad_token_id
        return pad_sequence(examples, batch_first=True, padding_value=pad_val)
