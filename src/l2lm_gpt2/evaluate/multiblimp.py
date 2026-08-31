"""Evaluate multilingual minimal pairs with MultiBLiMP.

Local data are read from ``data/eval_parsed/multiblimp/{lang}/*.jsonl`` and
must identify the two sentences and their phenomenon.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .score import batch_minimal_pair, DEFAULT_BATCH_SIZE
from .oov_tag import (
    find_vocab_paths, get_or_compute_tags,
    aggregate_by_tag, aggregate_by_phenom_tag, aggregate_by_attr_tag,
)

logger = logging.getLogger(__name__)

MULTIBLIMP_DATA_DIR = Path("data/eval_parsed/multiblimp")


def _item_attractor_groups(item: dict) -> list[str]:
    """Return every attractor condition to which an item belongs.

    Missing annotations are skipped. Membership is intentionally non-exclusive:
    an item may belong to both ``has_attractors_true`` and
    ``has_both_attractors``.
    """
    groups: list[str] = []
    ha = item.get("has_attractors")
    oc = item.get("only_has_congruent_attractors")
    oi = item.get("only_has_incongruent_attractors")
    if ha is not None:
        groups.append("has_attractors_true" if ha else "has_attractors_false")
    if oc is not None:
        groups.append("only_has_congruent_true" if oc else "only_has_congruent_false")
    if oi is not None:
        groups.append("only_has_incongruent_true" if oi else "only_has_incongruent_false")
    if ha is True and oc is False and oi is False:
        groups.append("has_both_attractors")
    return groups

# Checkpoint evaluations reuse immutable process-local dataset caches.
_local_cache: Dict[Tuple[str, str], List[dict]] = {}


def _load_local(lang: str, data_dir: Path) -> List[dict]:
    """Load and cache local records in deterministic file and record order."""
    cache_key = (lang, str(data_dir))
    if cache_key in _local_cache:
        logger.info(f"MultiBLiMP ({lang}): using cached local data ({len(_local_cache[cache_key])} items)")
        return _local_cache[cache_key]

    items: List[dict] = []

    parsed_dir = data_dir / lang

    if parsed_dir.is_dir():
        files = sorted(parsed_dir.glob("*.jsonl"))
        for path in files:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
    else:
        logger.warning(f"MultiBLiMP data not found at {parsed_dir}/*.jsonl")

    _local_cache[cache_key] = items
    return items


def eval_multiblimp(
    model,
    tokenizer,
    device,
    lang: str = "en",
    data_dir: Optional[Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_output_dir: Optional[str] = None,
    item_sink: Optional[List[dict]] = None,
) -> Dict[str, float]:
    """Evaluate MultiBLiMP by phenomenon, attractor condition, and overall.

    Args:
        model: Hugging Face causal language model.
        tokenizer: Tokenizer paired with the model.
        device: Torch scoring device.
        lang: Dataset language code.
        data_dir: Root of the local MultiBLiMP layout.
        batch_size: Number of sentences per scoring batch.

    Returns:
        {"multiblimp/{phenomenon}": accuracy, ..., "multiblimp/overall": overall}
    """
    if data_dir is None:
        data_dir = MULTIBLIMP_DATA_DIR
    items = _load_local(lang, data_dir)

    if not items:
        return {}

    model.eval()

    goods = [item["sen"] for item in items]
    bads = [item["wrong_sen"] for item in items]
    phenomena = [item.get("phenomenon", "unknown") for item in items]

    batch_results = batch_minimal_pair(
        model, tokenizer, goods, bads, device, batch_size=batch_size,
    )

    # Attractor groups are non-exclusive by construction.
    item_groups_list = [_item_attractor_groups(item) for item in items]

    phenom_correct = {}
    phenom_total = {}

    attr_conditions = [
        "has_attractors_true", "has_attractors_false",
        "only_has_congruent_true", "only_has_congruent_false",
        "only_has_incongruent_true", "only_has_incongruent_false",
        "has_both_attractors",
    ]
    attr_correct = {k: 0 for k in attr_conditions}
    attr_total = {k: 0 for k in attr_conditions}

    for i, (phenom, result) in enumerate(zip(phenomena, batch_results)):
        correct = result["correct"]

        if phenom not in phenom_correct:
            phenom_correct[phenom] = 0
            phenom_total[phenom] = 0
        if correct:
            phenom_correct[phenom] += 1
        phenom_total[phenom] += 1

        for grp in item_groups_list[i]:
            if correct:
                attr_correct[grp] += 1
            attr_total[grp] += 1

    results = {}
    total_correct = 0
    total_total = 0

    for phenom in sorted(phenom_correct.keys()):
        c = phenom_correct[phenom]
        t = phenom_total[phenom]
        acc = c / t if t > 0 else 0.0
        results[f"multiblimp/{phenom}"] = acc
        total_correct += c
        total_total += t
        logger.info(f"multiblimp/{phenom} {c}/{t} {acc:.4f}")

    overall = total_correct / total_total if total_total > 0 else 0.0
    results["multiblimp/overall"] = overall
    logger.info(f"multiblimp/overall {total_correct}/{total_total} {overall:.4f}")

    for key in attr_conditions:
        t = attr_total[key]
        if t > 0:
            c = attr_correct[key]
            acc = c / t
            results[f"multiblimp/{key}"] = acc
            logger.info(f"multiblimp/{key} {c}/{t} {acc:.4f}")

    l1_path, l2_path = find_vocab_paths(model_output_dir)
    tags = get_or_compute_tags(
        cache_key=("multiblimp", lang, str(data_dir)),
        items=items,
        get_good_text=lambda i: i["sen"],
        l1_path=l1_path, l2_path=l2_path,
        source_label="multiblimp/local",
    )
    if tags is not None:
        flags = [r["correct"] for r in batch_results]
        results.update(aggregate_by_tag(tags, flags, prefix="multiblimp"))
        results.update(aggregate_by_phenom_tag(phenomena, tags, flags, prefix="multiblimp"))
        results.update(aggregate_by_attr_tag(item_groups_list, tags, flags, prefix="multiblimp"))

    # ``items`` and ``batch_results`` remain aligned; missing annotations become
    # empty cells in the stable item-level CSV schema.
    if item_sink is not None:
        for i, (item, r) in enumerate(zip(items, batch_results)):
            tag = tags[i] if tags is not None and tags[i] is not None else ""
            item_sink.append({
                "benchmark": "multiblimp",
                "category": item.get("phenomenon", "unknown"),
                "paradigm": "",
                "item_idx": i,
                "oov_tag": tag,
                "has_attractors": item.get("has_attractors"),
                "only_has_congruent_attractors": item.get("only_has_congruent_attractors"),
                "only_has_incongruent_attractors": item.get("only_has_incongruent_attractors"),
                "sentence_good": item["sen"],
                "sentence_bad": item["wrong_sen"],
                "loss_good": r["loss_good"],
                "loss_bad": r["loss_bad"],
                "n_tokens_good": r["n_tokens_good"],
                "n_tokens_bad": r["n_tokens_bad"],
                "correct": r["correct"],
            })

    return results
