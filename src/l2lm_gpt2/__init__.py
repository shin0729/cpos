"""Training package for the dissociate L1-to-L2 GPT-2 experiment.

The package exposes the complete 50M-token training path: ordered JSONL
loading, joint-BPE dissociation, L1 training, restricted L2 training, and the
benchmark evaluations recorded during both phases.

Usage:
    python -m src.l2lm_gpt2.train_l2lm --help
"""

from .data_loader import (
    extract_text,
    iter_jsonl_texts,
    batchify_from_jsonl,
    chunk_from_jsonl,
)

from .model_builder import (
    init_model_fix,
    freeze_layers,
)

from .trainer import (
    run_training,
    BenchmarkEvalCallback,
)

from .evaluate import (
    eval_multiblimp,
    eval_clams,
    eval_jblimp,
    run_benchmark_suite,
)

__all__ = [
    "extract_text",
    "iter_jsonl_texts",
    "batchify_from_jsonl",
    "chunk_from_jsonl",
    "init_model_fix",
    "freeze_layers",
    "run_training",
    "BenchmarkEvalCallback",
    "eval_multiblimp",
    "eval_clams",
    "eval_jblimp",
    "run_benchmark_suite",
]
