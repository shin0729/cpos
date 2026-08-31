"""Evaluate Japanese minimal pairs with JBLiMP from Hugging Face.

Reference:
    Someya & Oseki (2023). JBLiMP: Japanese Benchmark of Linguistic Minimal Pairs.
    https://aclanthology.org/2023.findings-eacl.117/
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional

from .score import batch_minimal_pair, DEFAULT_BATCH_SIZE
from .oov_tag import (
    find_vocab_paths, get_or_compute_tags,
    aggregate_by_tag, aggregate_by_phenom_tag,
)

logger = logging.getLogger(__name__)

HF_DATASET_ID = "polm-stability/jblimp"
HF_DATASET_REVISION = "a9db3804717d828b5af0d50b04b96e10df0ed5d0"

# Checkpoint evaluations reuse immutable process-local dataset caches.
_hf_cache: List[dict] = []
_hf_loaded: bool = False


def _load_hf() -> List[dict]:
    """Load and cache JBLiMP from Hugging Face."""
    global _hf_cache, _hf_loaded

    if _hf_loaded:
        logger.info(f"JBLiMP: using cached data ({len(_hf_cache)} items)")
        return _hf_cache

    from datasets import load_dataset

    logger.info(
        f"Loading JBLiMP from HuggingFace: {HF_DATASET_ID} "
        f"(revision={HF_DATASET_REVISION})"
    )
    ds = load_dataset(
        HF_DATASET_ID,
        split="train",
        revision=HF_DATASET_REVISION,
    )
    _hf_cache = [
        {
            "good": row["good_sentence"],
            "bad": row["bad_sentence"],
            "phenomenon": row["phenomenon"],
            "paradigm": row["paradigm"],
        }
        for row in ds
    ]
    _hf_loaded = True
    return _hf_cache


def eval_jblimp(
    model,
    tokenizer,
    device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_output_dir: Optional[str] = None,
    item_sink: Optional[List[dict]] = None,
) -> Dict[str, float]:
    """Evaluate JBLiMP by phenomenon, paradigm, and overall.

    Args:
        model: Hugging Face causal language model.
        tokenizer: Tokenizer paired with the model.
        device: Torch scoring device.
        batch_size: Number of sentences per scoring batch.

    Returns:
        {
            "jblimp/{phenomenon}": accuracy,
            "jblimp/{phenomenon}/{paradigm}": accuracy,
            ...,
            "jblimp/overall": overall,
        }
    """
    items = _load_hf()

    if not items:
        return {}

    model.eval()

    goods = [item["good"] for item in items]
    bads = [item["bad"] for item in items]

    batch_results = batch_minimal_pair(
        model, tokenizer, goods, bads, device, batch_size=batch_size,
    )

    phenom_correct: Dict[str, int] = defaultdict(int)
    phenom_total: Dict[str, int] = defaultdict(int)
    paradigm_correct: Dict[str, int] = defaultdict(int)
    paradigm_total: Dict[str, int] = defaultdict(int)

    for item, result in zip(items, batch_results):
        phenomenon = item.get("phenomenon", "unknown")
        paradigm = item.get("paradigm", "unknown")
        paradigm_key = f"{phenomenon}/{paradigm}"

        phenom_total[phenomenon] += 1
        paradigm_total[paradigm_key] += 1
        if result["correct"]:
            phenom_correct[phenomenon] += 1
            paradigm_correct[paradigm_key] += 1

    results = {}
    total_correct = 0
    total_total = 0

    for phenom in sorted(phenom_total.keys()):
        correct = phenom_correct[phenom]
        total = phenom_total[phenom]
        acc = correct / total if total > 0 else 0.0
        results[f"jblimp/{phenom}"] = acc
        total_correct += correct
        total_total += total
        logger.info(f"jblimp/{phenom} {correct}/{total} {acc:.4f}")

        for pkey in sorted(paradigm_total.keys()):
            if not pkey.startswith(f"{phenom}/"):
                continue
            pc = paradigm_correct[pkey]
            pt = paradigm_total[pkey]
            pacc = pc / pt if pt > 0 else 0.0
            results[f"jblimp/{pkey}"] = pacc
            logger.info(f"  jblimp/{pkey} {pc}/{pt} {pacc:.4f}")

    overall = total_correct / total_total if total_total > 0 else 0.0
    results["jblimp/overall"] = overall
    logger.info(f"jblimp/overall {total_correct}/{total_total} {overall:.4f}")

    l1_path, l2_path = find_vocab_paths(model_output_dir)
    tags = get_or_compute_tags(
        cache_key=("jblimp", HF_DATASET_ID, HF_DATASET_REVISION),
        items=items,
        get_good_text=lambda i: i["good"],
        l1_path=l1_path, l2_path=l2_path,
        source_label="jblimp/hf",
    )
    if tags is not None:
        flags = [r["correct"] for r in batch_results]
        phenoms_per_item = [item.get("phenomenon", "unknown") for item in items]
        results.update(aggregate_by_tag(tags, flags, prefix="jblimp"))
        results.update(aggregate_by_phenom_tag(phenoms_per_item, tags, flags, prefix="jblimp"))

    # Items and scores remain aligned from loading through CSV emission.
    if item_sink is not None:
        for i, (item, r) in enumerate(zip(items, batch_results)):
            tag = tags[i] if tags is not None and tags[i] is not None else ""
            item_sink.append({
                "benchmark": "jblimp",
                "category": item.get("phenomenon", "unknown"),
                "paradigm": item.get("paradigm", ""),
                "item_idx": i,
                "oov_tag": tag,
                "sentence_good": item["good"],
                "sentence_bad": item["bad"],
                "loss_good": r["loss_good"],
                "loss_bad": r["loss_bad"],
                "n_tokens_good": r["n_tokens_good"],
                "n_tokens_bad": r["n_tokens_bad"],
                "correct": r["correct"],
            })

    return results
