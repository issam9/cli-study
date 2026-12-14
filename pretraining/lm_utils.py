from dataclasses import dataclass, field
from typing import Optional

from transformers import PreTrainedTokenizer

from dataset_classes import IterableTextDataset


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    config_name: Optional[str] = field(default=None)
    tokenizer_name: Optional[str] = field(default=None)
    cache_dir: Optional[str] = field(default=None)
    override_vocabsize: int = field(default=-1)


@dataclass
class DataTrainingArguments:
    l1_train_file: Optional[str] = field(default=None)
    l2_train_file: Optional[str] = field(default=None)
    eval_data_file: Optional[str] = field(default=None)
    block_size: int = field(default=-1)
    training_condition: str = field(default="bilingual")
    switch_step: int = field(default=64000)
    l1_ratio: int = field(default=1)
    l2_ratio: int = field(default=1)


def get_eval_dataset(args: DataTrainingArguments, tokenizer: PreTrainedTokenizer):
    return IterableTextDataset(
        file_path=args.eval_data_file,
        block_size=args.block_size,
        pad_token_id=tokenizer.pad_token_id,
        sep_token_id=tokenizer.sep_token_id,
    )
