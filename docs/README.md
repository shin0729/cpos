# Reproducibility

The executable specification is
[`config/config-cp_swap.json`](../config/config-cp_swap.json).

## Protocol

Each run trains a joint byte-level BPE vocabulary on L1 followed by English L2,
applies the selected vocabulary-overlap condition, trains GPT-2 on L1, and then
continues on L2 while updating only the token and position embeddings and final
layer normalization. Minimal-pair evaluations run throughout both phases and
once after L2 training.

Shared tokens are ranked by ascending mean L1/L2 frequency rank, with joint
token ID as the deterministic tie-breaker.

## Fixed settings

| Setting | Value |
|---|---:|
| GPT-2 layers / hidden size / attention heads | 12 / 768 / 12 |
| Joint BPE target size | 64,000 |
| Context length | 512 |
| Epochs | 8 for L1; 8 for L2 |
| Per-device batch size / gradient accumulation | 32 / 2 |
| Learning rate / weight decay | 5e-5 / 0.1 |
| Warm-up updates / schedule | 1,500 / cosine |
| Validation / benchmark interval | 0.05 / 0.1 epoch |
| Checkpoint interval | 1 epoch |
| Numerical mode | FP16 |

L1 updates all parameters. L2 updates only `transformer.wte.weight`,
`transformer.wpe.weight`, `transformer.ln_f.weight`, and
`transformer.ln_f.bias`.

## Experimental matrix

The complete matrix contains 72 runs: four L1 languages (`en`, `de`, `ru`,
`ja`) by two mixture ratios (`0`, `50`) by three overlap conditions (`full`,
`no`, `num1000`) by three seeds (`42`, `43`, `44`). For each seed, set both
`l1.lmtrainer.seed` and `l2.lmtrainer.seed` to the same value without changing
other settings.

## Outputs

Each run writes a timestamped directory under `data/models/` and a log under
`logs/train/dissociate/`. Model directories contain the tokenizer and vocabulary
artifacts, resolved configurations, training histories, checkpoints, final
models, and `item_eval_results.csv`. Reference runs use Weights & Biases.

Both phases call `transformers.set_seed`. Bitwise equality is not guaranteed
across GPU models or software versions; retain the documented environment and
report all three seeds.
