"""Command-line driver for the dissociate L1-to-L2 GPT-2 experiment."""

import argparse
import json
import logging
import os
from datetime import datetime

from torch import cuda
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from .evaluate import run_benchmark_suite
from .trainer import run_training

logger = logging.getLogger(__name__)


def _load_tokenizer(model_dir):
    """Load the tokenizer persisted beside a trained model."""
    tok_dirs = [
        d for d in os.listdir(model_dir)
        if os.path.isdir(os.path.join(model_dir, d)) and 'tokenizer' in d.lower()
    ]
    if tok_dirs:
        tok_path = os.path.join(model_dir, tok_dirs[0])
        return PreTrainedTokenizerFast.from_pretrained(tok_path)
    return PreTrainedTokenizerFast.from_pretrained(model_dir)


def _build_model_meta(model_output_dir):
    """Recover fixed item-level CSV metadata from ``training_config.json``.

    The same upward search used for surface vocabularies covers a model,
    checkpoint, phase, or run directory. Missing fields remain empty, and this
    driver labels item-level evaluation as ``final``.
    """
    from .evaluate.oov_tag import _candidate_dirs

    meta = {
        "eval_step": "final",
        "model_name": "",
        "level": "",
        "seed": "",
        "config_type": "",
        "train_lang": "",
    }
    if not model_output_dir:
        return meta

    for d in _candidate_dirs(model_output_dir):
        cfg_path = os.path.join(d, "training_config.json")
        if not os.path.isfile(cfg_path):
            continue
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        meta["model_name"] = cfg.get("model_name") or ""
        meta["level"] = cfg.get("level") or ""
        seed = cfg.get("lmtrainer", {}).get("seed")
        if seed is None:
            seed = cfg.get("seed")
        meta["seed"] = "" if seed is None else seed
        meta["train_lang"] = cfg.get("lang") or ""
        cfp = cfg.get("config_fp") or ""
        meta["config_type"] = cfp.split('.')[0].split('-')[-1] if cfp else ""
        break

    return meta


def _run_evaluations(model, tokenizer, device, args, use_wandb, model_output_dir=None):
    """Evaluate every benchmark registered for the requested language."""
    item_sink = []

    all_results = run_benchmark_suite(
        model, tokenizer, device,
        eval_langs=args.eval_lang,
        requested_benchmarks=None,
        model_output_dir=model_output_dir,
        item_sink=item_sink,
    )

    if item_sink and model_output_dir:
        from .evaluate.item_results import write_item_results_csv
        out_csv = os.path.join(model_output_dir, "item_eval_results.csv")
        write_item_results_csv(out_csv, item_sink, extra_cols=_build_model_meta(model_output_dir))

    if use_wandb and all_results:
        import wandb
        wandb.log(all_results)

    return all_results


def _extract_lmtrainer_kwargs(lmtrainer_dict):
    """Select the configuration keys accepted by ``run_training``.

    Dataset-size and split keys do not parameterize the prepared-JSONL path.
    """
    exclude_keys = {"data_size_for_lm", "data_size_for_tokenizer", "val_ratio"}
    return {k: v for k, v in lmtrainer_dict.items() if k not in exclude_keys}


def _save_surface_vocabs(base_dir, l1_fp, l2_fp):
    """Persist L1/L2 surface vocabularies used to stratify benchmark results."""
    from .evaluate.oov_tag import (
        build_surface_vocab, save_vocab_json,
        preload_vocab_sets,
        L1_VOCAB_FILENAME, L2_VOCAB_FILENAME,
    )

    os.makedirs(base_dir, exist_ok=True)

    logger.info(f"Building L1 surface vocab from {l1_fp} ...")
    save_vocab_json(
        build_surface_vocab(l1_fp),
        os.path.join(base_dir, L1_VOCAB_FILENAME),
        l1_fp,
    )
    logger.info(f"Building L2 surface vocab from {l2_fp} ...")
    save_vocab_json(
        build_surface_vocab(l2_fp),
        os.path.join(base_dir, L2_VOCAB_FILENAME),
        l2_fp,
    )

    preload_vocab_sets(base_dir)


def _save_training_config(term_output_dir, config_fp, config_dict_for_term,
                          level, lang, train_jsonl, dev_jsonl, model_train,
                          vocab_strategy, tokenizer_path, device, model_name):
    """Persist the complete phase configuration beside its model artifacts."""
    training_config = {
        "config_fp": config_fp,
        "lang": lang,
        "level": level,
        "train_jsonl": train_jsonl,
        "dev_jsonl": dev_jsonl,
        "model_train": model_train,
        "vocab_strategy": vocab_strategy,
        "tokenizer_path": tokenizer_path,
        "device": device,
        "model_name": model_name,
        **config_dict_for_term,
    }
    save_path = os.path.join(term_output_dir, "training_config.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved training config to {save_path}")


def main(l1_fp, l2_fp, config_fp, device, lang, l2_lang, base_dir,
         l1_model_name, l2_model_name, l1_dev_fp, l2_dev_fp, l2_test_fp,
         overlap_rate, overlap_num, args, use_wandb):
    """Run the paired experiment in its fixed tokenizer, L1, then L2 order.

    Tokenizers and surface vocabularies are shared run-level artifacts. The L1
    model is trained from scratch and reloaded as the frozen source for L2;
    final item-level evaluation is performed only after L2 training.
    """
    with open(config_fp) as f:
        config_dict = json.load(f)

    for nth in config_dict:
        for cat in config_dict[nth]:
            for key in config_dict[nth][cat]:
                val = config_dict[nth][cat][key]
                if isinstance(val, str) and val.replace('_', '').isdigit():
                    config_dict[nth][cat][key] = int(val)

    from .tokenizer.dissociate import build_dissociate_tokenizers

    vocab_size = config_dict['l1']['lmtrainer']['vocab_size']
    context_length = config_dict['l1']['lmtrainer']['context_length']

    if overlap_num is not None:
        logger.info(f"Building dissociate tokenizers (num={overlap_num}) ...")
    else:
        logger.info(f"Building dissociate tokenizers (rate={overlap_rate}) ...")
    prebuilt_tok_l1, prebuilt_tok_l2, prebuilt_model_vocab_size = (
        build_dissociate_tokenizers(
            l1_train_jsonl=l1_fp,
            l2_train_jsonl=l2_fp,
            vocab_size=vocab_size,
            context_length=context_length,
            overlap_rate=overlap_rate,
            save_dir=base_dir,
            overlap_num=overlap_num,
        )
    )

    _save_surface_vocabs(base_dir, l1_fp, l2_fp)

    print('\n' + '=' * 100 + f'Training GPT-2 on L1 ({l1_fp}) from scratch...')
    l1_output_dir = os.path.join(base_dir, 'l1')
    os.makedirs(l1_output_dir, exist_ok=True)
    _save_training_config(
        l1_output_dir, config_fp, config_dict['l1'],
        level="L1", lang=lang, train_jsonl=l1_fp, dev_jsonl=l1_dev_fp,
        model_train=None, vocab_strategy="dissociate",
        tokenizer_path=None, device=device, model_name=l1_model_name,
    )
    run_training(
        output_dir=l1_output_dir,
        model_name=l1_model_name,
        train_jsonl=l1_fp,
        config_dict=config_dict['l1'],
        lang=lang,
        dev_jsonl=l1_dev_fp,
        model_train=None,
        vocab_strategy="dissociate",
        tokenizer_path=None,
        level="L1",
        use_wandb=use_wandb,
        device=device,
        prebuilt_tokenizer=prebuilt_tok_l1,
        prebuilt_model_vocab_size=prebuilt_model_vocab_size,
        **_extract_lmtrainer_kwargs(config_dict['l1']['lmtrainer']),
    )
    model = AutoModelForCausalLM.from_pretrained(l1_output_dir)
    tokenizer = _load_tokenizer(l1_output_dir)
    model.to(device)

    if use_wandb:
        import wandb
        wandb.finish()
        wandb.init(
            project="multi-hierarchical-generalization",
            entity=None,
            name=f"L1L2-L2-{l2_model_name}",
        )

    l2_model_source = os.path.join(base_dir, 'l1')
    print('\n' + '=' * 100 + f'Training GPT-2 on L2 ({l2_fp})...')
    l2_output_dir = os.path.join(base_dir, 'l2')
    os.makedirs(l2_output_dir, exist_ok=True)
    _save_training_config(
        l2_output_dir, config_fp, config_dict['l2'],
        level="L2", lang=l2_lang, train_jsonl=l2_fp, dev_jsonl=l2_dev_fp,
        model_train=l2_model_source, vocab_strategy="dissociate",
        tokenizer_path=None, device=device, model_name=l2_model_name,
    )
    run_training(
        output_dir=l2_output_dir,
        model_name=l2_model_name,
        train_jsonl=l2_fp,
        config_dict=config_dict['l2'],
        lang=l2_lang,
        dev_jsonl=l2_dev_fp,
        test_jsonl=l2_test_fp,
        model_train=l2_model_source,
        vocab_strategy="dissociate",
        tokenizer_path=None,
        level="L2",
        use_wandb=use_wandb,
        device=device,
        prebuilt_tokenizer=prebuilt_tok_l2,
        prebuilt_model_vocab_size=prebuilt_model_vocab_size,
        **_extract_lmtrainer_kwargs(config_dict['l2']['lmtrainer']),
    )
    model = AutoModelForCausalLM.from_pretrained(l2_output_dir)
    tokenizer = _load_tokenizer(l2_output_dir)
    model.to(device)

    _run_evaluations(
        model, tokenizer, device, args, use_wandb,
        model_output_dir=l2_output_dir,
    )


if __name__ == "__main__":
    os.environ['CURL_CA_BUNDLE'] = ''

    parser = argparse.ArgumentParser(description="train the dissociate L1-to-L2 GPT-2 experiment")
    parser.add_argument("--lang", required=True, help="L1 language code (en, ja, de, ru)")
    parser.add_argument("--l1_fp", required=True, help="L1 train JSONL")
    parser.add_argument("--l1_dev_fp", required=True, help="L1 dev JSONL")
    parser.add_argument("--l2_fp", required=True, help="L2 train JSONL")
    parser.add_argument("--l2_dev_fp", required=True, help="L2 dev JSONL")
    parser.add_argument("--l2_test_fp", required=True, help="L2 test JSONL")
    parser.add_argument("--l2_lang", default="en", help="L2 language code")
    parser.add_argument("--use_wandb", action="store_true", default=True)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--gpu", default=0)
    parser.add_argument("--config_fp", default="config/config-cp_swap.json")
    parser.add_argument("--vocab_strategy", default="dissociate", choices=["dissociate"])
    parser.add_argument("--overlap_rate", type=float, default=0.0)
    parser.add_argument("--overlap_num", type=int, default=None)
    parser.add_argument("--eval_lang", nargs="+", default=None)

    args = parser.parse_args()
    if args.overlap_num is not None and args.overlap_rate > 0.0:
        parser.error("--overlap_rate and --overlap_num are mutually exclusive.")

    config_type = args.config_fp.split('.')[0].split('-')[-1]
    timestamp = datetime.now().strftime("%m%d-%H%M%S")
    base_dir = os.path.join("data", "models", timestamp)

    l1_basename = os.path.basename(args.l1_fp).replace('.jsonl', '')
    l1_mix_info = (
        l1_basename.replace('train_', '', 1)
        if l1_basename.startswith('train_') else l1_basename
    )
    l1_model_name = f'l2lm-{args.lang}-{l1_mix_info}-{config_type}'

    l2_basename = os.path.basename(args.l2_fp).replace('.jsonl', '')
    l2_mix_info = (
        l2_basename.replace('train_', '', 1)
        if l2_basename.startswith('train_') else l2_basename
    )
    l2_model_name = f'l2lm-{args.lang}_{args.l2_lang}-{l2_mix_info}-{config_type}'

    if args.eval_lang is None:
        args.eval_lang = [args.l2_lang]

    use_wandb = args.use_wandb and not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(
            project="multi-hierarchical-generalization",
            entity=None,
            name=f"L1L2-L1-{l1_model_name}",
        )
    else:
        print('not using wandb')
        os.environ["WANDB_DISABLED"] = "true"

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = 'cuda:0' if cuda.is_available() else 'cpu'

    os.makedirs(base_dir, exist_ok=True)

    main(
        args.l1_fp,
        args.l2_fp,
        args.config_fp,
        device,
        lang=args.lang,
        l2_lang=args.l2_lang,
        base_dir=base_dir,
        l1_model_name=l1_model_name,
        l2_model_name=l2_model_name,
        l1_dev_fp=args.l1_dev_fp,
        l2_dev_fp=args.l2_dev_fp,
        l2_test_fp=args.l2_test_fp,
        overlap_rate=args.overlap_rate,
        overlap_num=args.overlap_num,
        args=args,
        use_wandb=use_wandb,
    )
