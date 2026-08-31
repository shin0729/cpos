"""Shared construction utility for the dissociate tokenizers."""

import os
import warnings

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = {"<|endoftext|>", "<unk>"}


def _wrap_and_save(
    tok: Tokenizer,
    context_length: int,
    save_path: str,
) -> PreTrainedTokenizerFast:
    """Wrap a raw tokenizer with the study's EOS/padding convention and save it."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*vocabulary could be corrupted.*")
        hf_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            model_max_length=context_length,
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
        )
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        hf_tok.save_pretrained(save_path)
    return hf_tok
