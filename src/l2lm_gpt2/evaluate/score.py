"""Score linguistic minimal pairs in batches with a causal language model."""

from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F

DEFAULT_BATCH_SIZE = 64


def _compute_per_sentence_loss(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    end_lengths: Optional[List[Optional[int]]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean token loss and the scored-token count for each sentence.

    Args:
        model: Hugging Face causal language model.
        input_ids: Padded tensor of shape ``[batch, max_len]``.
        attention_mask: Tensor of shape ``[batch, max_len]``.
        end_lengths: Optional number of final tokens scored per sentence.

    Returns:
        Per-sentence mean losses and scored-token counts, each shaped ``[batch]``.
    """
    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask).logits

    # Align each next-token target with the logits that predict it.
    shift_logits = logits[:, :-1, :].contiguous()   # [B, L-1, V]
    shift_labels = input_ids[:, 1:].contiguous()     # [B, L-1]
    shift_mask = attention_mask[:, 1:].contiguous()   # [B, L-1]

    # Some benchmarks score only a fixed-length suffix of each sentence.
    if end_lengths is not None:
        batch_size, seq_len = shift_mask.shape
        for i, el in enumerate(end_lengths):
            if el is None:
                continue
            valid_positions = shift_mask[i].nonzero(as_tuple=True)[0]
            if len(valid_positions) > el:
                # Retain the final ``el`` non-padding target positions.
                shift_mask[i, :valid_positions[-el]] = 0

    # Unreduced cross entropy is required for sentence-level normalization.
    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction='none',
    ).view(shift_logits.size(0), shift_logits.size(1))  # [B, L-1]

    # Padding and excluded prefix positions contribute neither loss nor count.
    per_token_loss = per_token_loss * shift_mask.float()
    token_counts = shift_mask.float().sum(dim=1)
    per_sentence_loss = per_token_loss.sum(dim=1) / token_counts.clamp(min=1)

    return per_sentence_loss, token_counts


def batch_minimal_pair(
    model,
    tokenizer,
    sentences_good: List[str],
    sentences_bad: List[str],
    device: torch.device,
    end_length: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> List[Dict[str, Union[float, bool]]]:
    """Score aligned grammatical and ungrammatical sentences in batches.

    Args:
        model: Hugging Face causal language model.
        tokenizer: Tokenizer paired with the model.
        sentences_good: Grammatical members of the pairs.
        sentences_bad: Ungrammatical members in corresponding order.
        device: Torch device used for scoring.
        end_length: Optional number of sentence-final tokens to score.
        batch_size: Number of sentences, not pairs, per scoring batch.

    Returns:
        [{"loss_good": float, "loss_bad": float, "correct": bool}, ...]
    """
    assert len(sentences_good) == len(sentences_bad)
    n = len(sentences_good)
    if n == 0:
        return []

    # Concatenation gives good and bad sentences identical batching semantics.
    all_sentences = sentences_good + sentences_bad
    end_lengths = [end_length] * len(all_sentences) if end_length is not None else None

    # GPT-2 has no native padding token; EOS reproduces the training convention.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    all_losses = []
    all_counts = []
    for start in range(0, len(all_sentences), batch_size):
        batch_sents = all_sentences[start:start + batch_size]
        encoded = tokenizer(
            batch_sents, return_tensors="pt", padding=True, truncation=False,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        batch_end_lengths = None
        if end_lengths is not None:
            batch_end_lengths = end_lengths[start:start + batch_size]

        losses, counts = _compute_per_sentence_loss(
            model, input_ids, attention_mask, end_lengths=batch_end_lengths,
        )
        all_losses.append(losses)
        all_counts.append(counts)

    all_losses = torch.cat(all_losses, dim=0)  # [2*n]
    all_counts = torch.cat(all_counts, dim=0)  # [2*n]
    good_losses = all_losses[:n]
    bad_losses = all_losses[n:]
    good_counts = all_counts[:n]
    bad_counts = all_counts[n:]

    results = []
    for i in range(n):
        lg = good_losses[i].item()
        lb = bad_losses[i].item()
        results.append({
            "loss_good": lg,
            "loss_bad": lb,
            "correct": lg < lb,
            "n_tokens_good": int(good_counts[i].item()),
            "n_tokens_bad": int(bad_counts[i].item()),
        })
    return results
