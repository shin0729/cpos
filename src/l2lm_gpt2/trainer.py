"""Configure and execute one L1 or L2 training phase without altering its recipe."""

import json
import math
import os
import logging

import torch
from torch.utils.data import DataLoader
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    TrainerCallback,
    set_seed,
)

from .data_loader import chunk_from_jsonl, _tokenize_and_chunk
from .model_builder import init_model_fix


logger = logging.getLogger(__name__)


class TestPPLCallback(TrainerCallback):
    """Measure held-out L2 test perplexity whenever development evaluation runs.

    Coupling the two evaluations preserves the checkpoint schedule and gives
    each development measurement a directly comparable test measurement.
    """

    def __init__(self, test_dataset, data_collator, batch_size=8,
                 device=None, use_wandb=False):
        self.test_dataset = test_dataset
        self.data_collator = data_collator
        self.batch_size = batch_size
        self.device = device
        self.use_wandb = use_wandb

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        model = kwargs['model']
        model.eval()

        loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            collate_fn=self.data_collator,
            shuffle=False,
        )

        total_loss = 0.0
        total_steps = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                outputs = model(input_ids=input_ids, labels=labels)
                total_loss += outputs.loss.item()
                total_steps += 1

        avg_loss = total_loss / total_steps if total_steps > 0 else float("inf")
        ppl = math.exp(avg_loss)
        logger.info(f"eval_l2test_ppl={ppl:.2f} (eval_l2test_loss={avg_loss:.4f})")

        if metrics is not None:
            metrics["eval_l2test_loss"] = avg_loss
            metrics["eval_l2test_ppl"] = ppl

        if self.use_wandb:
            import wandb
            wandb.log({
                "eval_l2test_loss": avg_loss,
                "eval_l2test_ppl": ppl,
                "train/global_step": state.global_step,
            })

        model.train()


class BenchmarkEvalCallback(TrainerCallback):
    """Run the language-appropriate minimal-pair suite at fixed update intervals."""

    def __init__(self, benchmark_eval_steps, eval_langs=None, eval_benchmarks=None,
                 device=None, use_wandb=False):
        self.benchmark_eval_steps = benchmark_eval_steps
        self.eval_langs = eval_langs
        self.eval_benchmarks = eval_benchmarks
        self.device = device
        self.use_wandb = use_wandb

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 0:
            return
        if state.global_step % self.benchmark_eval_steps != 0:
            return

        model = kwargs['model']
        tokenizer = kwargs.get('processing_class') or kwargs.get('tokenizer')
        if tokenizer is None:
            return

        from .evaluate import run_benchmark_suite

        model.eval()
        all_results = run_benchmark_suite(
            model, tokenizer, self.device,
            eval_langs=self.eval_langs,
            requested_benchmarks=self.eval_benchmarks,
            model_output_dir=args.output_dir,
        )
        model.train()

        if all_results:
            logger.info(f"Benchmark eval at step {state.global_step}: {all_results}")
            if self.use_wandb:
                import wandb
                wandb.log({**all_results, "train/global_step": state.global_step})


def run_training(
    output_dir,
    model_name,
    train_jsonl,
    config_dict,
    lang,
    dev_jsonl=None,
    test_jsonl=None,
    model_train=None,
    seed=42,
    vocab_size=None,
    target_num_toks_for_lm=None,
    num_train_epochs=None,
    context_length=None,
    save_every_n_words=None,
    save_at_n_words=None,
    layers_to_unfreeze=None,
    vocab_strategy="resize",
    tokenizer_path=None,
    level="L1",
    valid_steps=None,
    valid_epochs=None,
    benchmark_eval_steps=None,
    benchmark_eval_epochs=None,
    save_every_n_epochs=None,
    logging_steps=None,
    logging_epochs=None,
    eval_lang=None,
    eval_benchmarks=None,
    use_wandb=False,
    device=None,
    prebuilt_tokenizer=None,
    prebuilt_model_vocab_size=None,
):
    """Execute one phase of the fixed experimental training pipeline.

    The paired dissociate tokenizers are constructed once by the outer driver.
    This function then chunks the selected corpus, initializes or reloads the
    model, derives all epoch-based intervals with Hugging Face's step
    convention, attaches the prescribed evaluations, and trains the model.
    """
    if eval_lang is None:
        eval_lang = [lang]

    lm_config_dict = config_dict['lm']
    trainer_config_dict = config_dict['lm_training']

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    logger.setLevel(logging.INFO)
    set_seed(seed)

    if prebuilt_tokenizer is None:
        raise ValueError(
            "dissociate strategy requires a prebuilt tokenizer (constructed in train_l2lm.py)."
        )
    logger.info(f"Using prebuilt tokenizer ({vocab_strategy} mode, level={level})")
    tokenizer = prebuilt_tokenizer
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model_vocab_size = prebuilt_model_vocab_size
    eos_id = tokenizer.eos_token_id

    logger.info("Tokenizing data from JSONL")
    datasets = chunk_from_jsonl(
        train_jsonl, tokenizer, context_length, dev_jsonl=dev_jsonl,
    )
    print(f'Length of train data={len(datasets["train"])}')
    if 'validation' in datasets:
        print(f'Length of validation data={len(datasets["validation"])}')
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    if not model_train:
        logger.info(f"Initialising GPT-2 from scratch ({vocab_strategy} mode, full vocab)")
    else:
        logger.info(f"Loading the pretrained GPT-2 ({vocab_strategy} mode, no resize)")
    model = init_model_fix(
        model_train, lm_config_dict, model_vocab_size,
        context_length, eos_id, layers_to_unfreeze,
    )

    hf_tokenizer = tokenizer

    model_size = sum(t.numel() for t in model.parameters())
    print(f"Model parameter size: {model_size / 1000 ** 2:.1f}M parameters")
    trainable_params = sum(t.numel() for t in model.parameters() if t.requires_grad == True)
    print(f"Trainable parameter size: {trainable_params / 1000 ** 2:.1f}M parameters")
    toks_per_step = (
        trainer_config_dict['per_device_train_batch_size']
        * trainer_config_dict['gradient_accumulation_steps']
        * context_length
    )

    # Match the optimizer-step count used by Hugging Face Trainer exactly.
    steps_per_epoch = (
        math.ceil(len(datasets["train"]) / trainer_config_dict['per_device_train_batch_size'])
        // trainer_config_dict['gradient_accumulation_steps']
    )
    logger.info(f"steps_per_epoch={steps_per_epoch:.1f}")

    # Convert every epoch-relative interval from the same optimizer-step count.
    if save_every_n_epochs is not None:
        save_every_n_words = None  # Epoch-based saving has precedence.
    if valid_epochs is not None:
        valid_steps = max(1, int(valid_epochs * steps_per_epoch))
        logger.info(f"valid_epochs={valid_epochs} -> valid_steps={valid_steps}")
    if logging_epochs is not None:
        logging_steps = max(1, int(logging_epochs * steps_per_epoch))
        logger.info(f"logging_epochs={logging_epochs} -> logging_steps={logging_steps}")
    if benchmark_eval_epochs is not None:
        benchmark_eval_steps = max(1, int(benchmark_eval_epochs * steps_per_epoch))
        logger.info(f"benchmark_eval_epochs={benchmark_eval_epochs} -> benchmark_eval_steps={benchmark_eval_steps}")

    use_epoch_mode = num_train_epochs is not None
    if use_epoch_mode and target_num_toks_for_lm is not None:
        logger.warning("Both num_train_epochs and target_num_toks_for_lm specified. "
                       "Using num_train_epochs.")
    if not use_epoch_mode and target_num_toks_for_lm is None:
        raise ValueError("Either num_train_epochs or target_num_toks_for_lm must be specified.")

    if use_epoch_mode:
        max_steps = -1  # HF Trainer: -1 means use num_train_epochs
    else:
        max_steps = int(target_num_toks_for_lm / toks_per_step)

    callbacks = []
    if save_every_n_epochs is None:
        raise IOError("No saving method specified.")
    hf_save_steps = max(1, int(save_every_n_epochs * steps_per_epoch))
    hf_logging_steps = hf_save_steps
    logger.info(f"save_every_n_epochs={save_every_n_epochs} -> save_steps={hf_save_steps}")

    if logging_steps is not None:
        hf_logging_steps = logging_steps

    do_eval = dev_jsonl is not None and valid_steps is not None and 'validation' in datasets
    eval_dataset = datasets.get('validation', None)

    class PPLLoggingCallback(TrainerCallback):
        """Add perplexity derived from validation loss to the evaluation record."""

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics is None:
                return
            eval_loss = metrics.get("eval_loss")
            if eval_loss is not None:
                ppl = math.exp(eval_loss)
                metrics["eval_ppl"] = ppl
                logger.info(f"eval_ppl={ppl:.2f} (eval_loss={eval_loss:.4f})")

    if do_eval:
        callbacks.append(PPLLoggingCallback())

    if test_jsonl and do_eval:
        from datasets import Dataset
        test_chunks = _tokenize_and_chunk(test_jsonl, tokenizer, context_length)
        test_dataset = Dataset.from_dict({"input_ids": test_chunks})
        logger.info(f"l2test dataset size: {len(test_dataset)} chunks from {test_jsonl}")
        callbacks.append(TestPPLCallback(
            test_dataset=test_dataset,
            data_collator=data_collator,
            batch_size=trainer_config_dict['per_device_train_batch_size'],
            device=device,
            use_wandb=use_wandb,
        ))

    if benchmark_eval_steps is not None:
        callbacks.append(BenchmarkEvalCallback(
            benchmark_eval_steps=benchmark_eval_steps,
            eval_langs=eval_lang,
            eval_benchmarks=eval_benchmarks,
            device=device,
            use_wandb=use_wandb,
        ))

    training_args_kwargs = dict(
        report_to=["wandb"] if use_wandb else "none",
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        fp16=True,
        do_train=True,
        do_eval=do_eval,
        do_predict=False,
        save_steps=hf_save_steps,
        logging_steps=hf_logging_steps,
        seed=seed,
        **trainer_config_dict,
    )

    if use_epoch_mode:
        training_args_kwargs['num_train_epochs'] = num_train_epochs
    else:
        training_args_kwargs['max_steps'] = max_steps

    if do_eval:
        training_args_kwargs['eval_steps'] = valid_steps
        training_args_kwargs['eval_strategy'] = "steps"

    training_args = TrainingArguments(**training_args_kwargs)

    trainer = Trainer(
        model=model,
        tokenizer=hf_tokenizer,
        args=training_args,
        data_collator=data_collator,
        train_dataset=datasets['train'],
        eval_dataset=eval_dataset if do_eval else None,
        callbacks=callbacks or None,
    )

    trainer.train()

    log_history_path = os.path.join(output_dir, "log_history.json")
    with open(log_history_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved training log history to {log_history_path}")

    trainer.save_model()
