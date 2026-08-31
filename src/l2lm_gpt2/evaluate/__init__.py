"""Route each experiment language to its prescribed minimal-pair benchmarks.

MultiBLiMP, CLAMS, and JBLiMP are scored with a Hugging Face causal language
model under a single shared minimal-pair criterion.
"""

from .multiblimp import eval_multiblimp
from .clams import eval_clams
from .jblimp import eval_jblimp
from .score import batch_minimal_pair
from .lang_config import (
    get_available_benchmarks,
    get_multiblimp_lang,
    get_clams_lang,
)

import logging

_logger = logging.getLogger(__name__)


def run_benchmark_suite(model, tokenizer, device, eval_langs=None, requested_benchmarks=None,
                        model_output_dir=None, item_sink=None):
    """Evaluate the benchmark set defined for each requested language.

    Args:
        model: Model to evaluate.
        tokenizer: Tokenizer paired with ``model``.
        device: Torch device holding the model and scoring batches.
        eval_langs: ISO 639-1 codes; defaults to English.
        requested_benchmarks: Optional subset such as ``{"multiblimp", "clams"}``.
            ``None`` runs every benchmark registered for each language.
        model_output_dir: When set, surface vocabularies are found by walking
            upward from this directory and OOV-stratified metrics are emitted.
        item_sink: Optional list receiving item-level records. Training-time
            callbacks omit it; final evaluation uses it to write one CSV.

    Returns:
        A flat mapping from metric names to scores and item counts.
    """
    if eval_langs is None:
        eval_langs = ["en"]
    if requested_benchmarks is not None:
        requested_benchmarks = set(requested_benchmarks)

    def _collect(lang, fn):
        """Evaluate once and annotate only the records appended by that call."""
        if item_sink is None:
            return fn(item_sink=None)
        start = len(item_sink)
        out = fn(item_sink=item_sink)
        for rec in item_sink[start:]:
            rec["lang"] = lang
        return out

    all_results = {}
    multi_lang = len(eval_langs) > 1

    for lang in eval_langs:
        available = get_available_benchmarks(lang)
        benchmarks = (available & requested_benchmarks) if requested_benchmarks else available

        if requested_benchmarks:
            skipped = requested_benchmarks - available
            if skipped:
                _logger.info(f"[{lang}] skipping benchmarks not available: {skipped}")

        prefix = f"{lang}/" if multi_lang else ""

        if "multiblimp" in benchmarks:
            mb_lang = get_multiblimp_lang(lang)
            results = _collect(lang, lambda item_sink: eval_multiblimp(
                model, tokenizer, device, lang=mb_lang,
                model_output_dir=model_output_dir, item_sink=item_sink))
            all_results.update({f"{prefix}{k}": v for k, v in results.items()})
        if "clams" in benchmarks:
            clams_lang = get_clams_lang(lang)
            if clams_lang is not None:
                results = _collect(lang, lambda item_sink: eval_clams(
                    model, tokenizer, device, lang=clams_lang,
                    model_output_dir=model_output_dir, item_sink=item_sink))
                all_results.update({f"{prefix}{k}": v for k, v in results.items()})
            else:
                _logger.info(f"[{lang}] CLAMS language mapping not found, skipping")
        if "jblimp" in benchmarks:
            results = _collect(lang, lambda item_sink: eval_jblimp(
                model, tokenizer, device,
                model_output_dir=model_output_dir, item_sink=item_sink))
            all_results.update({f"{prefix}{k}": v for k, v in results.items()})

    return all_results


__all__ = [
    "eval_multiblimp",
    "eval_clams",
    "eval_jblimp",
    "batch_minimal_pair",
    "get_available_benchmarks",
    "get_multiblimp_lang",
    "get_clams_lang",
    "run_benchmark_suite",
]
