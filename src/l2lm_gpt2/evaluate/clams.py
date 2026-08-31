"""Evaluate multilingual minimal pairs with CLAMS.

Data are read from ``data/eval_parsed/clams/{lang}/{phenomenon}.jsonl`` and
must provide ``sen`` and ``wrong_sen``. Raw records are retained so that
``pretokenized_text`` remains available for OOV stratification.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .score import batch_minimal_pair, DEFAULT_BATCH_SIZE
from .oov_tag import (
    find_vocab_paths, get_or_compute_tags,
    aggregate_by_tag, aggregate_by_phenom_tag,
)

logger = logging.getLogger(__name__)

CLAMS_DATA_DIR = Path("data/eval_parsed/clams")

# Checkpoint evaluations reuse the same immutable, process-local data cache.
_local_cache: Dict[tuple, Dict[str, List[dict]]] = {}


def _load_local(lang: str, data_dir: Path) -> Dict[str, List[dict]]:
    """Load and cache one language as a phenomenon-indexed mapping.

    Files whose stem starts with ``error_`` are excluded, exactly as in the
    original evaluation. Files and records otherwise preserve lexical and file
    order, respectively.
    """
    cache_key = (lang, str(data_dir))
    if cache_key in _local_cache:
        logger.info(f"CLAMS ({lang}): using cached local data ({len(_local_cache[cache_key])} phenomena)")
        return _local_cache[cache_key]

    lang_dir = data_dir / lang
    if not lang_dir.exists():
        logger.warning(f"CLAMS data directory not found: {lang_dir}")
        _local_cache[cache_key] = {}
        return _local_cache[cache_key]

    phenoms: Dict[str, List[dict]] = {}
    for phenom_file in sorted(lang_dir.glob("*.jsonl")):
        if phenom_file.stem.startswith("error_"):
            continue
        items: List[dict] = []
        with open(phenom_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        phenoms[phenom_file.stem] = items
    _local_cache[cache_key] = phenoms
    return phenoms


def eval_clams(
    model,
    tokenizer,
    device,
    lang: str = "en",
    data_dir: Optional[Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_output_dir: Optional[str] = None,
    item_sink: Optional[List[dict]] = None,
) -> Dict[str, float]:
    """Evaluate CLAMS by phenomenon and over the complete selected language.

    ``model_output_dir`` additionally enables surface-vocabulary strata.

    Args:
        model: Hugging Face causal language model.
        tokenizer: Tokenizer paired with the model.
        device: Torch scoring device.
        lang: ISO 639-1 language code.
        data_dir: Root of the local CLAMS layout.
        batch_size: Number of sentences per scoring batch.
        model_output_dir: Starting directory for locating L1/L2 surface vocabularies.

    Returns:
        {"clams/{phenomenon}": accuracy, ..., "clams/overall": overall,
         "clams/by_oov/{tag}": acc, "clams/{phenom}/by_oov/{tag}": acc, ...}
    """
    if data_dir is None:
        data_dir = CLAMS_DATA_DIR

    all_phenoms = _load_local(lang, data_dir)
    if not all_phenoms:
        return {}

    target_names = sorted(all_phenoms.keys())

    model.eval()

    results = {}
    total_correct = 0
    total_total = 0

    # These parallel arrays retain the exact scoring order used by OOV tags.
    all_items: List[dict] = []
    all_phenom_labels: List[str] = []
    all_flags: List[bool] = []

    pending: List[dict] = []

    for phenom_name in target_names:
        items = all_phenoms[phenom_name]
        goods = [it["sen"] for it in items]
        bads = [it["wrong_sen"] for it in items]

        batch_results = batch_minimal_pair(
            model, tokenizer, goods, bads, device, batch_size=batch_size,
        )
        correct = sum(1 for r in batch_results if r["correct"])
        total = len(batch_results)

        acc = correct / total if total > 0 else 0.0
        results[f"clams/{phenom_name}"] = acc
        total_correct += correct
        total_total += total
        logger.info(f"clams/{phenom_name} {correct}/{total} {acc:.4f}")

        all_items.extend(items)
        all_phenom_labels.extend([phenom_name] * len(items))
        all_flags.extend(r["correct"] for r in batch_results)

        if item_sink is not None:
            for it, r in zip(items, batch_results):
                pending.append({
                    "benchmark": "clams",
                    "category": phenom_name,
                    "paradigm": "",
                    "sentence_good": it["sen"],
                    "sentence_bad": it["wrong_sen"],
                    "loss_good": r["loss_good"],
                    "loss_bad": r["loss_bad"],
                    "n_tokens_good": r["n_tokens_good"],
                    "n_tokens_bad": r["n_tokens_bad"],
                    "correct": r["correct"],
                })

    overall = total_correct / total_total if total_total > 0 else 0.0
    results["clams/overall"] = overall
    logger.info(f"clams/overall {total_correct}/{total_total} {overall:.4f}")

    l1_path, l2_path = find_vocab_paths(model_output_dir)
    tags = get_or_compute_tags(
        cache_key=("clams", lang, str(data_dir)),
        items=all_items,
        get_good_text=lambda i: i["sen"],
        l1_path=l1_path, l2_path=l2_path,
        source_label="clams",
    )
    if tags is not None:
        results.update(aggregate_by_tag(tags, all_flags, prefix="clams"))
        results.update(aggregate_by_phenom_tag(all_phenom_labels, tags, all_flags, prefix="clams"))
        if item_sink is not None:
            for rec, tag in zip(pending, tags):
                rec["oov_tag"] = tag if tag is not None else ""

    if item_sink is not None:
        for i, rec in enumerate(pending):
            rec.setdefault("oov_tag", "")
            rec["item_idx"] = i
        item_sink.extend(pending)

    return results
