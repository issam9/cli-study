import logging
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from packaging import version
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import (
    AlbertTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
from transformers.trainer_callback import TrainerState
from transformers.trainer_pt_utils import IterableDatasetShard
from transformers.trainer_utils import (
    ShardedDDPOption,
    TrainOutput,
    get_last_checkpoint,
    has_length,
    speed_metrics,
)
from transformers.utils import WEIGHTS_NAME, is_sagemaker_mp_enabled, is_torch_tpu_available

from dataset_classes import (
    BilingualIterableTextDataset,
    DataCollatorForLanguageModeling,
    IterableTextDataset,
)
from lm_utils import DataTrainingArguments, ModelArguments, get_eval_dataset

TRAINER_STATE_NAME = "trainer_state.json"
logger = logging.getLogger(__name__)


class TwoStageTrainer(Trainer):
    def __init__(self, *args, switch_step=None, stage2_dataset=None, **kwargs):
        super().__init__(*args, **kwargs)
        if switch_step is None or stage2_dataset is None:
            raise ValueError("TwoStageTrainer requires 'switch_step' and 'stage2_dataset'.")
        self.switch_step = switch_step
        self.stage2_dataset = stage2_dataset
        self.original_max_steps = self.args.max_steps

    def train(
        self,
        resume_from_checkpoint: Optional[Union[str, bool]] = None,
        trial: Union["optuna.Trial", Dict[str, Any]] = None,
        ignore_keys_for_eval: Optional[List[str]] = None,
        **kwargs,
    ):
        resume_from_checkpoint = None if not resume_from_checkpoint else resume_from_checkpoint
        self.switched = False
        self._memory_tracker.start()
        args = self.args
        self.is_in_train = True

        if (args.fp16_full_eval or args.bf16_full_eval) and not args.do_train:
            self._move_model_to_device(self.model, args.device)

        if "model_path" in kwargs:
            resume_from_checkpoint = kwargs.pop("model_path")
            warnings.warn("`model_path` is deprecated. Use `resume_from_checkpoint`.", FutureWarning)
        if len(kwargs) > 0:
            raise TypeError(f"train() received unexpected kwargs: {', '.join(list(kwargs.keys()))}.")

        self._hp_search_setup(trial)

        model_reloaded = False
        if self.model_init is not None:
            set_seed(args.seed)
            self.model = self.call_model_init(trial)
            model_reloaded = True
            self.optimizer, self.lr_scheduler = None, None

        if isinstance(resume_from_checkpoint, bool) and resume_from_checkpoint:
            resume_from_checkpoint = get_last_checkpoint(args.output_dir)
            if resume_from_checkpoint is None:
                raise ValueError(f"No valid checkpoint found in {args.output_dir}")

        if resume_from_checkpoint is not None:
            if not os.path.isfile(os.path.join(resume_from_checkpoint, WEIGHTS_NAME)):
                raise ValueError(f"Can't find a valid checkpoint at {resume_from_checkpoint}")
            logger.info(f"Loading model from {resume_from_checkpoint}.")
            if not args.deepspeed:
                state_dict = torch.load(os.path.join(resume_from_checkpoint, WEIGHTS_NAME), map_location="cpu")
                self._load_state_dict_in_model(state_dict)
                del state_dict

        if model_reloaded:
            if self.place_model_on_device:
                self._move_model_to_device(self.model, args.device)
            self.model_wrapped = self.model

        train_dataloader = self.get_train_dataloader()
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size

        len_dataloader = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = max(len_dataloader // args.gradient_accumulation_steps, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                num_train_samples = args.max_steps * total_train_batch_size
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:
            max_steps = args.max_steps
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(f"args.max_steps must be positive when dataloader has no length, got {args.max_steps}")

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                raise ValueError("--debug underflow_overflow is not supported under DP.")
            debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = (
            self.sharded_ddp is not None and self.sharded_ddp != ShardedDDPOption.SIMPLE
            or is_sagemaker_mp_enabled()
        )
        if not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.is_hyper_param_search = trial is not None

        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        model = self._wrap_model(self.model_wrapped)
        if model is not self.model:
            self.model_wrapped = model

        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Total train batch size = {total_train_batch_size}")
        logger.info(f"  Total optimization steps = {max_steps}")

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = (
                    (self.state.global_step % num_update_steps_per_epoch) * args.gradient_accumulation_steps
                )
                if self.is_local_process_zero() and not args.disable_tqdm:
                    steps_trained_progress_bar = tqdm(total=steps_trained_in_current_epoch)
                    steps_trained_progress_bar.set_description("Skipping the first batches")

        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        self.state.trial_name = self.hp_name(trial) if self.hp_name is not None else None
        self.state.trial_params = None
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        tr_loss = torch.tensor(0.0).to(args.device)
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        if not args.ignore_data_skip:
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if version.parse(torch.__version__) < version.parse("1.11") or not is_random_sampler:
                    for _ in train_dataloader:
                        break
                else:
                    _ = list(train_dataloader.sampler)

        for epoch in range(epochs_trained, num_train_epochs):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            elif hasattr(train_dataloader, "dataset") and isinstance(train_dataloader.dataset, IterableDatasetShard):
                train_dataloader.dataset.set_epoch(epoch)

            epoch_iterator = train_dataloader
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            step = -1
            epoch_iterator_iter = iter(epoch_iterator)

            for step in range(steps_in_epoch):
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                if (
                    self.switch_step is not None
                    and self.stage2_dataset is not None
                    and not self.switched
                    and self.state.global_step >= self.switch_step
                ):
                    logger.info(f"Switching to stage 2 dataset at step {self.state.global_step}...")
                    self.train_dataset = self.stage2_dataset
                    self.switched = True
                    train_dataloader = self.get_train_dataloader()
                    epoch_iterator = train_dataloader
                    epoch_iterator_iter = iter(epoch_iterator)

                inputs = next(epoch_iterator_iter)

                if step % args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                if (
                    ((step + 1) % args.gradient_accumulation_steps != 0)
                    and args.local_rank != -1
                    and args._no_sync_in_gradient_accumulation
                ):
                    with model.no_sync():
                        tr_loss_step = self.training_step(model, inputs)
                else:
                    tr_loss_step = self.training_step(model, inputs)

                if (
                    args.logging_nan_inf_filter
                    and not is_torch_tpu_available()
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step

                self.current_flos += float(self.floating_point_ops(inputs))

                if (step + 1) % args.gradient_accumulation_steps == 0 or (
                    steps_in_epoch <= args.gradient_accumulation_steps and (step + 1) == steps_in_epoch
                ):
                    if args.max_grad_norm is not None and args.max_grad_norm > 0:
                        if self.do_grad_scaling:
                            self.scaler.unscale_(self.optimizer)
                        if hasattr(self.optimizer, "clip_grad_norm"):
                            self.optimizer.clip_grad_norm(args.max_grad_norm)
                        elif hasattr(model, "clip_grad_norm_"):
                            model.clip_grad_norm_(args.max_grad_norm)
                        else:
                            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                    optimizer_was_run = True
                    if self.do_grad_scaling:
                        scale_before = self.scaler.get_scale()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        scale_after = self.scaler.get_scale()
                        optimizer_was_run = scale_before <= scale_after
                    else:
                        self.optimizer.step()

                    if optimizer_was_run:
                        self.lr_scheduler.step()

                    model.zero_grad()
                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)
                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break

            if step < 0:
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)

            if self.control.should_training_stop:
                break

        if args.past_index and hasattr(self, "_past"):
            delattr(self, "_past")

        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics("train", start_time, num_samples=num_train_samples, num_steps=self.state.max_steps)
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False
        self._memory_tracker.stop_and_update_metrics(metrics)
        self.log(metrics)
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        return TrainOutput(self.state.global_step, train_loss, metrics)


def create_stage_datasets(data_args, tokenizer):
    stage1_dataset = IterableTextDataset(
        file_path=data_args.l1_train_file,
        block_size=data_args.block_size,
        pad_token_id=tokenizer.pad_token_id,
        sep_token_id=tokenizer.sep_token_id,
    )

    if data_args.training_condition == "bilingual":
        stage2_dataset = BilingualIterableTextDataset(
            l1_file_path=data_args.l1_train_file,
            l2_file_path=data_args.l2_train_file,
            block_size=data_args.block_size,
            pad_token_id=tokenizer.pad_token_id,
            sep_token_id=tokenizer.sep_token_id,
            l1_ratio=data_args.l1_ratio,
            l2_ratio=data_args.l2_ratio,
        )
    elif data_args.training_condition == "monolingual":
        stage2_dataset = IterableTextDataset(
            file_path=data_args.l2_train_file,
            block_size=data_args.block_size,
            pad_token_id=tokenizer.pad_token_id,
            sep_token_id=tokenizer.sep_token_id,
        )
    else:
        raise ValueError(f"Unknown training condition: {data_args.training_condition}")

    return stage1_dataset, stage2_dataset


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    training_args.save_strategy = "no"
    training_args.save_total_limit = 1

    final_model_path = os.path.join(training_args.output_dir, "pytorch_model.bin")
    if os.path.isdir(training_args.output_dir) and os.path.isfile(final_model_path):
        print(f"Model already found: {final_model_path}")
        return

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    set_seed(training_args.seed)

    config_source = model_args.config_name or model_args.model_name_or_path
    if not config_source:
        raise ValueError("Must provide --config_name or --model_name_or_path.")
    config = AutoConfig.from_pretrained(config_source, cache_dir=model_args.cache_dir)

    tokenizer_path = model_args.tokenizer_name or model_args.model_name_or_path
    if not tokenizer_path:
        raise ValueError("Must provide --tokenizer_name or --model_name_or_path.")

    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, cache_dir=model_args.cache_dir, keep_accents=True)
    except Exception:
        tokenizer = AlbertTokenizer.from_pretrained(tokenizer_path, keep_accents=True)

    config.bos_token_id = tokenizer.cls_token_id
    config.eos_token_id = tokenizer.sep_token_id
    config.pad_token_id = tokenizer.pad_token_id
    config.vocab_size = model_args.override_vocabsize if model_args.override_vocabsize > 0 else len(tokenizer)

    if model_args.model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, config=config)
    else:
        model = AutoModelForCausalLM.from_config(config)

    model.resize_token_embeddings(config.vocab_size)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")

    if data_args.training_condition == "random":
        os.makedirs(training_args.output_dir, exist_ok=True)
        model.save_pretrained(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)
        config.save_pretrained(training_args.output_dir)
        print(f"Saved randomly initialized model to {training_args.output_dir}")
        return

    if not data_args.l1_train_file or not data_args.l2_train_file:
        raise ValueError("Must specify --l1_train_file and --l2_train_file.")
    if data_args.eval_data_file is None and training_args.do_eval:
        raise ValueError("Must specify --eval_data_file when --do_eval is set.")

    data_args.block_size = config.n_positions
    stage1_dataset, stage2_dataset = create_stage_datasets(data_args, tokenizer)
    eval_dataset = get_eval_dataset(data_args, tokenizer) if training_args.do_eval else None
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer)

    trainer = TwoStageTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=stage1_dataset,
        eval_dataset=eval_dataset,
        stage2_dataset=stage2_dataset,
        switch_step=data_args.switch_step,
    )

    if training_args.do_train:
        train_result = trainer.train()
        trainer.save_model()
        tokenizer.save_pretrained(training_args.output_dir)
        config.save_pretrained(training_args.output_dir)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    if training_args.do_eval:
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(eval_dataset)
        metrics["perplexity"] = math.exp(metrics["eval_loss"])
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
