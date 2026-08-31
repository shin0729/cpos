"""Read JSONL corpora and convert them into fixed-length language-model blocks."""

import json
from typing import Iterator

from datasets import Dataset, DatasetDict


def extract_text(record: dict) -> str:
    """Extract the training string represented by one JSONL record.

    ``pretokenized_text`` is authoritative when present; ``sentence_text`` is
    the compatibility fallback used by the original corpora.
    """
    return record.get("pretokenized_text") or record.get("sentence_text", "")


def iter_jsonl_texts(jsonl_path: str) -> Iterator[str]:
    """Yield non-empty training strings from a UTF-8 JSONL file in file order."""
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = extract_text(record)
            if text:
                yield text


def batchify_from_jsonl(jsonl_path: str, batch_size: int = 1_000) -> Iterator[list[str]]:
    """Yield ordered text batches for deterministic tokenizer training."""
    batch: list[str] = []
    for text in iter_jsonl_texts(jsonl_path):
        batch.append(text)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _tokenize_and_chunk(jsonl_path: str, tokenizer, context_length: int) -> list[list[int]]:
    """Tokenize a corpus and retain only complete ``context_length`` blocks.

    An EOS token separates successive records. The final incomplete block is
    deliberately discarded, matching the training data used in the study.
    """
    toks: list[int] = []
    for text in iter_jsonl_texts(jsonl_path):
        outputs = tokenizer(text, truncation=False)
        toks.extend(outputs["input_ids"])
        toks.append(tokenizer.eos_token_id)

    chunks = []
    for start_idx in range(0, len(toks), context_length):
        chunk = toks[start_idx : start_idx + context_length]
        if len(chunk) == context_length:
            chunks.append(chunk)
    return chunks


def chunk_from_jsonl(
    train_jsonl: str,
    tokenizer,
    context_length: int,
    dev_jsonl: str = None,
) -> DatasetDict:
    """Build the train and optional validation splits consumed by ``Trainer``.

    Train and development files are chunked independently, so tokens never
    cross a split boundary.
    """
    train_chunks = _tokenize_and_chunk(train_jsonl, tokenizer, context_length)
    result = {"train": Dataset.from_dict({"input_ids": train_chunks})}

    if dev_jsonl:
        dev_chunks = _tokenize_and_chunk(dev_jsonl, tokenizer, context_length)
        result["validation"] = Dataset.from_dict({"input_ids": dev_chunks})

    return DatasetDict(result)
