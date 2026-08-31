"""Construct the paired tokenizers used by the dissociate intervention.

A single BPE model is trained on the concatenated L1 and L2 corpora. Selected
tokens in the cross-corpus intersection retain shared IDs; every other
intersection token is shifted only in L2 from ``[0, V)`` to ``[V, V + D)``.
"""

import json as _json
import logging
import math
import os
import warnings
from collections import Counter
from itertools import chain
from typing import Optional

from tokenizers import Tokenizer
from tokenizers.implementations import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast

from ..data_loader import batchify_from_jsonl
from .common import SPECIAL_TOKENS, _wrap_and_save

logger = logging.getLogger(__name__)


def _train_joint_byte_level_bpe(
    l1_train_jsonl: str,
    l2_train_jsonl: str,
    vocab_size: int,
):
    """Train one byte-level BPE tokenizer over L1 followed by L2."""
    tokenizer = ByteLevelBPETokenizer(add_prefix_space=False)
    batches = chain(
        batchify_from_jsonl(l1_train_jsonl),
        batchify_from_jsonl(l2_train_jsonl),
    )
    tokenizer.train_from_iterator(
        batches,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<unk>"],
    )
    return tokenizer._tokenizer


def _tokenize_and_count(jsonl_path: str, hf_tokenizer: PreTrainedTokenizerFast) -> Counter:
    """Count token IDs in one JSONL corpus under the joint tokenizer."""
    counts: Counter = Counter()
    for batch in batchify_from_jsonl(jsonl_path):
        encodings = hf_tokenizer(batch, add_special_tokens=False)["input_ids"]
        for ids in encodings:
            counts.update(ids)
    return counts


def _apply_dissociate_offset_for_l2(
    raw_joint: Tokenizer,
    dissociated_str_sorted: list,
    vocab_size: int,
) -> Tokenizer:
    """Shift only dissociated token IDs into ``[V, V + D)`` for L2.

    ``dissociated_str_sorted`` follows ascending joint ID order. Assigning
    ``V + index`` in that order is part of the experimental specification;
    every other token retains its joint ID.
    """
    data = _json.loads(raw_joint.to_str())
    new_id_map = {tok: vocab_size + i for i, tok in enumerate(dissociated_str_sorted)}

    data["model"]["vocab"] = {
        tok: new_id_map.get(tok, tid)
        for tok, tid in data["model"]["vocab"].items()
    }
    for at in data.get("added_tokens", []):
        if at["content"] in new_id_map:
            at["id"] = new_id_map[at["content"]]

    return Tokenizer.from_str(_json.dumps(data))


def _compute_dissociate_remap(
    raw_joint: Tokenizer,
    counts_l1: Counter,
    counts_l2: Counter,
    vocab_size: int,
    overlap_rate: float,
    overlap_num: Optional[int] = None,
) -> tuple[Tokenizer, Tokenizer, int, dict]:
    """Select the shared vocabulary and derive the paired L1/L2 tokenizers.

    ``overlap_num`` retains at most that many intersection tokens. Otherwise,
    ``floor(overlap_rate * |intersection|)`` tokens are retained; rates 1 and
    0 therefore share all or none of the intersection. Candidates are ordered
    by ascending mean L1/L2 frequency rank, with ascending joint ID as the
    deterministic tie-breaker.

    Returns:
        (raw_l1, raw_l2, total_vocab_size, meta)
    """
    data = _json.loads(raw_joint.to_str())
    vocab: dict = data["model"]["vocab"]  # {token_str: joint_id}
    id_to_str = {tid: tok for tok, tid in vocab.items()}

    special_ids = {vocab[tok] for tok in SPECIAL_TOKENS if tok in vocab}

    l1_used = set(counts_l1.keys()) - special_ids
    l2_used = set(counts_l2.keys()) - special_ids
    intersection = l1_used & l2_used

    # Rank 1 denotes the most frequent token in each corpus.
    l1_sorted = sorted(counts_l1.items(), key=lambda x: -x[1])
    l1_rank = {tid: i + 1 for i, (tid, _) in enumerate(l1_sorted)}
    l2_sorted = sorted(counts_l2.items(), key=lambda x: -x[1])
    l2_rank = {tid: i + 1 for i, (tid, _) in enumerate(l2_sorted)}

    def _key(tid: int):
        return ((l1_rank[tid] + l2_rank[tid]) / 2.0, tid)

    sorted_intersection = sorted(intersection, key=_key)
    if overlap_num is not None:
        s = min(overlap_num, len(sorted_intersection))
        mode = "num"
    else:
        s = min(math.floor(overlap_rate * len(intersection)), len(sorted_intersection))
        mode = "rate"
    overlap_ids = set(sorted_intersection[:s])
    dissociated_ids = set(sorted_intersection[s:])
    d = len(dissociated_ids)
    sorted_overlap = sorted_intersection[:s]

    # Ascending joint IDs determine the newly allocated L2 IDs.
    dissociated_sorted = sorted(dissociated_ids)
    dissociated_str_sorted = [id_to_str[tid] for tid in dissociated_sorted]

    total_vocab_size = vocab_size + d

    # L1 is an independent clone of the unchanged joint tokenizer.
    raw_l1 = Tokenizer.from_str(raw_joint.to_str())
    # L2 alone receives the dissociated offset.
    raw_l2 = _apply_dissociate_offset_for_l2(
        raw_joint, dissociated_str_sorted, vocab_size,
    )

    meta = {
        "mode": mode,
        "overlap_rate": overlap_rate if mode == "rate" else None,
        "overlap_num": overlap_num if mode == "num" else None,
        "vocab_size_joint": vocab_size,
        "intersection_size": len(intersection),
        "shared_count": s,
        "dissociated_count": d,
        "total_vocab_size": total_vocab_size,
        "l1_unique_size": len(l1_used - l2_used),
        "l2_unique_size": len(l2_used - l1_used),
        "overlap_tokens": [id_to_str[tid] for tid in sorted_overlap],
        "dissociated_tokens_sorted_by_joint_id": dissociated_str_sorted,
    }
    logger.info(
        f"Dissociate: mode={mode}, |intersection|={len(intersection)}, S={s}, D={d}, "
        f"total_vocab_size={total_vocab_size}"
    )

    return raw_l1, raw_l2, total_vocab_size, meta


def build_dissociate_tokenizers(
    l1_train_jsonl: str,
    l2_train_jsonl: str,
    vocab_size: int,
    context_length: int,
    overlap_rate: float,
    save_dir: str,
    overlap_num: Optional[int] = None,
) -> tuple[PreTrainedTokenizerFast, PreTrainedTokenizerFast, int]:
    """Train the joint BPE model and materialize the L1/L2 tokenizers.

    The persisted raw tokenizer and remapping metadata make the precise token
    partition auditable after training.

    Returns:
        (tok_l1, tok_l2, total_vocab_size)
    """
    logger.info("Training joint BPE tokenizer on L1+L2 ...")
    raw_joint = _train_joint_byte_level_bpe(
        l1_train_jsonl, l2_train_jsonl, vocab_size,
    )

    os.makedirs(save_dir, exist_ok=True)
    raw_joint_path = os.path.join(save_dir, "raw_joint_tokenizer.json")
    with open(raw_joint_path, "w", encoding="utf-8") as f:
        f.write(raw_joint.to_str())
    logger.info(f"Saved raw joint tokenizer to {raw_joint_path}")

    # Count both corpora under this exact joint vocabulary before remapping IDs.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*vocabulary could be corrupted.*")
        joint_hf = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(raw_joint.to_str()),
            model_max_length=context_length,
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
        )

    logger.info("Counting token frequencies on L1 corpus ...")
    counts_l1 = _tokenize_and_count(l1_train_jsonl, joint_hf)
    logger.info("Counting token frequencies on L2 corpus ...")
    counts_l2 = _tokenize_and_count(l2_train_jsonl, joint_hf)

    raw_l1, raw_l2, total_vocab_size, meta = _compute_dissociate_remap(
        raw_joint, counts_l1, counts_l2, vocab_size, overlap_rate,
        overlap_num=overlap_num,
    )

    meta_path = os.path.join(save_dir, "dissociate_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        _json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved dissociate metadata to {meta_path}")

    tok_l1 = _wrap_and_save(
        raw_l1, context_length, os.path.join(save_dir, "l1-tokenizer"),
    )
    tok_l2 = _wrap_and_save(
        raw_l2, context_length, os.path.join(save_dir, "l2-tokenizer"),
    )

    return tok_l1, tok_l2, total_vocab_size
