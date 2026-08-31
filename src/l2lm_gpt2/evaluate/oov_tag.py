"""Stratify evaluation items by their coverage in the two training corpora.

Surface vocabularies are obtained by lowercasing and whitespace-splitting the
training strings. Each grammatical sentence is assigned one of four tags:

* ``L1_and_L2``: every word occurs in both corpora;
* ``L1_only``: every word occurs in L1 but not every word occurs in L2;
* ``L2_only``: the converse of ``L1_only``;
* ``OOV``: a word occurs in neither corpus, or neither corpus covers the whole
  sentence.
"""

import json
import logging
import os
from collections import Counter
from typing import Callable, Optional

from ..data_loader import iter_jsonl_texts

logger = logging.getLogger(__name__)

TAGS = ("L1_and_L2", "L1_only", "L2_only", "OOV")

L1_VOCAB_FILENAME = "l1_surface_vocab.json"
L2_VOCAB_FILENAME = "l2_surface_vocab.json"

_set_cache: dict[str, frozenset[str]] = {}
_hf_fallback_warned: set[str] = set()
# (cache_key, l1_path, l2_path) -> [tag_per_item, ...]
# The vocabulary paths are part of the key so checkpoint evaluations cannot
# accidentally reuse tags from a different training run.
_tag_cache: dict[tuple, list[Optional[str]]] = {}
_tag_cache_logged: set[tuple] = set()


def build_surface_vocab(jsonl_path: str) -> Counter:
    """Count lowercased, whitespace-delimited surface words in a JSONL corpus."""
    counts: Counter = Counter()
    for text in iter_jsonl_texts(jsonl_path):
        counts.update(text.lower().split())
    return counts


def save_vocab_json(vocab: Counter, out_path: str, source_jsonl: str) -> None:
    """Persist word frequencies and the normalization metadata used to obtain them."""
    n_total = sum(vocab.values())
    payload = {
        "meta": {
            "source_jsonl": source_jsonl,
            "n_unique": len(vocab),
            "n_total": n_total,
            "lower": True,
            "split": "whitespace",
        },
        "vocab": dict(vocab),
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    logger.info(
        f"Saved surface vocab to {out_path} (unique={len(vocab)}, total={n_total})"
    )


def load_vocab_set(path: str) -> frozenset[str]:
    """Load and cache the immutable word set represented by a vocabulary JSON."""
    if path in _set_cache:
        return _set_cache[path]
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    vocab = payload.get("vocab", payload)
    s = frozenset(vocab.keys())
    _set_cache[path] = s
    return s


def _candidate_dirs(model_dir: str) -> list[str]:
    """Enumerate directories that may own a model's run-level vocabularies.

    A supplied path may denote a run, phase, final model, or checkpoint. The
    ordered search covers that path, its phase directory, and the run root.
    """
    candidates: list[str] = []
    md = model_dir.rstrip(os.sep)
    parts = md.split(os.sep)

    if parts and "checkpoint" in parts[-1]:
        level_dir = os.sep.join(parts[:-1])
    else:
        level_dir = md

    base_dir = os.path.dirname(level_dir)

    for d in (md, level_dir, base_dir):
        if d and d not in candidates:
            candidates.append(d)
    return candidates


def find_vocab_paths(
    model_dir: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Locate the L1 and L2 vocabulary JSON files associated with a model.

    Paths, rather than loaded sets, form part of the tag-cache identity. A
    missing file is reported and represented by ``None``.
    """
    if not model_dir:
        return None, None

    l1_path: Optional[str] = None
    l2_path: Optional[str] = None
    for d in _candidate_dirs(model_dir):
        if l1_path is None:
            p = os.path.join(d, L1_VOCAB_FILENAME)
            if os.path.isfile(p):
                l1_path = p
        if l2_path is None:
            p = os.path.join(d, L2_VOCAB_FILENAME)
            if os.path.isfile(p):
                l2_path = p
        if l1_path is not None and l2_path is not None:
            break

    if l1_path is None:
        logger.warning(
            f"L1 surface vocab not found near {model_dir}; OOV tagging disabled for L1."
        )
    if l2_path is None:
        logger.warning(
            f"L2 surface vocab not found near {model_dir}; OOV tagging disabled for L2."
        )
    return l1_path, l2_path


def preload_vocab_sets(base_dir: str) -> None:
    """Eagerly validate and cache both run-level surface vocabularies.

    Performing this check before GPU training exposes malformed or unreadable
    artifacts immediately rather than during a later checkpoint evaluation.
    """
    for fn, label in ((L1_VOCAB_FILENAME, "L1"), (L2_VOCAB_FILENAME, "L2")):
        p = os.path.join(base_dir, fn)
        if os.path.isfile(p):
            try:
                s = load_vocab_set(p)
                logger.info(f"Preloaded {label} surface vocab from {p} ({len(s)} unique)")
            except Exception as e:
                logger.warning(f"Failed to preload {label} surface vocab from {p}: {e}")
        else:
            logger.info(f"{label} surface vocab not present at {p} (skipping preload)")


def get_good_words(item: dict, fallback_text: str, source_label: str = "") -> list[str]:
    """Recover the normalized surface words for a grammatical test sentence.

    ``pretokenized_text`` is authoritative. Sources lacking that field fall
    back to the displayed sentence and emit one warning per source.
    """
    pretok = item.get("pretokenized_text")
    if pretok:
        return pretok.lower().split()
    if source_label and source_label not in _hf_fallback_warned:
        logger.warning(
            f"pretokenized_text not present (source={source_label!r}); "
            f"falling back to raw sentence.lower().split() for OOV tagging."
        )
        _hf_fallback_warned.add(source_label)
    return fallback_text.lower().split()


def classify(
    words: list[str],
    l1: Optional[frozenset[str]],
    l2: Optional[frozenset[str]],
) -> Optional[str]:
    """Assign the four-way coverage tag, or ``None`` when tagging is unavailable."""
    if l1 is None or l2 is None:
        return None
    if not words:
        return None

    has_oov = False
    in_l1_all = True
    in_l2_all = True
    for w in words:
        in_l1 = w in l1
        in_l2 = w in l2
        if not in_l1:
            in_l1_all = False
        if not in_l2:
            in_l2_all = False
        if not in_l1 and not in_l2:
            has_oov = True

    if has_oov:
        return "OOV"
    if in_l1_all and in_l2_all:
        return "L1_and_L2"
    if in_l1_all:
        return "L1_only"
    if in_l2_all:
        return "L2_only"
    return "OOV"


def get_or_compute_tags(
    cache_key: tuple,
    items: list,
    get_good_text: Callable[[dict], str],
    l1_path: Optional[str],
    l2_path: Optional[str],
    source_label: str = "",
) -> Optional[list[Optional[str]]]:
    """Return item tags memoized by data identity and both vocabulary paths.

    Tagging is skipped when either vocabulary is unavailable. Cache events are
    logged so repeated checkpoint evaluations remain auditable.

    Args:
        cache_key: Identity shared with the evaluator's data cache.
        items: Evaluation records in scoring order.
        get_good_text: Function returning an item's grammatical sentence.
        l1_path: L1 surface-vocabulary path.
        l2_path: L2 surface-vocabulary path.
        source_label: Label included in fallback warnings.
    """
    if l1_path is None or l2_path is None:
        return None

    full_key = (cache_key, l1_path, l2_path)
    cached = _tag_cache.get(full_key)
    if cached is not None:
        if full_key not in _tag_cache_logged:
            logger.info(f"OOV tag cache hit (key={cache_key}, n={len(cached)})")
            _tag_cache_logged.add(full_key)
        return cached

    l1 = load_vocab_set(l1_path)
    l2 = load_vocab_set(l2_path)
    tags: list[Optional[str]] = []
    for item in items:
        words = get_good_words(item, get_good_text(item), source_label)
        tags.append(classify(words, l1, l2))
    _tag_cache[full_key] = tags
    logger.info(
        f"OOV tag cache miss (key={cache_key}, n={len(tags)}); computed and stored"
    )
    return tags


def aggregate_by_tag(
    tags: list[Optional[str]],
    correct_flags: list[bool],
    prefix: str,
) -> dict[str, float]:
    """Return benchmark accuracy and item count for each non-empty OOV stratum."""
    out: dict[str, float] = {}
    if all(t is None for t in tags):
        return out

    correct = {t: 0 for t in TAGS}
    total = {t: 0 for t in TAGS}
    for t, c in zip(tags, correct_flags):
        if t is None:
            continue
        total[t] += 1
        if c:
            correct[t] += 1
    for t in TAGS:
        n = total[t]
        if n == 0:
            continue
        out[f"{prefix}/by_oov/{t}"] = correct[t] / n
        out[f"{prefix}/by_oov/{t}_n"] = n
    return out


def aggregate_by_phenom_tag(
    phenoms: list[str],
    tags: list[Optional[str]],
    correct_flags: list[bool],
    prefix: str,
) -> dict[str, float]:
    """Cross-tabulate phenomenon and OOV tag, omitting empty cells."""
    out: dict[str, float] = {}
    if all(t is None for t in tags):
        return out

    bucket_correct: dict[tuple[str, str], int] = {}
    bucket_total: dict[tuple[str, str], int] = {}
    for p, t, c in zip(phenoms, tags, correct_flags):
        if t is None:
            continue
        key = (p, t)
        bucket_total[key] = bucket_total.get(key, 0) + 1
        if c:
            bucket_correct[key] = bucket_correct.get(key, 0) + 1

    for (p, t), n in sorted(bucket_total.items()):
        c = bucket_correct.get((p, t), 0)
        out[f"{prefix}/{p}/by_oov/{t}"] = c / n
        out[f"{prefix}/{p}/by_oov/{t}_n"] = n
    return out


def aggregate_by_attr_tag(
    item_groups: list[list[str]],
    tags: list[Optional[str]],
    correct_flags: list[bool],
    prefix: str,
) -> dict[str, float]:
    """Cross-tabulate non-exclusive item groups and OOV tags.

    Unlike phenomena, MultiBLiMP attractor groups may overlap. Each membership
    therefore contributes independently; empty cells are omitted.
    """
    out: dict[str, float] = {}
    if all(t is None for t in tags):
        return out

    bucket_correct: dict[tuple[str, str], int] = {}
    bucket_total: dict[tuple[str, str], int] = {}
    for groups, t, c in zip(item_groups, tags, correct_flags):
        if t is None:
            continue
        for g in groups:
            key = (g, t)
            bucket_total[key] = bucket_total.get(key, 0) + 1
            if c:
                bucket_correct[key] = bucket_correct.get(key, 0) + 1

    for (g, t), n in sorted(bucket_total.items()):
        c = bucket_correct.get((g, t), 0)
        out[f"{prefix}/{g}/by_oov/{t}"] = c / n
        out[f"{prefix}/{g}/by_oov/{t}_n"] = n
    return out
