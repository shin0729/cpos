# Evaluation data

Evaluation data are not included. Place CLAMS and MultiBLiMP JSONL files under
`data/eval_parsed`; JBLiMP is loaded from Hugging Face.

| Benchmark | Source | License |
|---|---|---|
| CLAMS (Mueller et al., 2020) | [repository](https://github.com/aaronmueller/clams), [paper](https://aclanthology.org/2020.acl-main.490/) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| MultiBLiMP (Jumelet et al., 2026) | [dataset](https://huggingface.co/datasets/jumelet/multiblimp), [paper](https://aclanthology.org/2026.tacl-1.10/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| JBLiMP (Someya and Oseki, 2023) | [dataset](https://huggingface.co/datasets/polm-stability/jblimp), [paper](https://aclanthology.org/2023.findings-eacl.117/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

The repository's MIT license covers only the software. Dataset records and
outputs containing them remain subject to the licenses above.

## CLAMS

Use `data/eval_parsed/clams/<language>/<phenomenon>.jsonl` for `en`, `de`, and
`ru`. The reference inputs contain these seven phenomena:

- linear: `long_vp_coord`, `simple_agrmt`, `vp_coord`
- hierarchical: `obj_rel_across_anim`, `obj_rel_within_anim`, `prep_anim`, `subj_rel`

Expected totals are 51,780 (`en`), 47,820 (`de`), and 40,120 (`ru`). Each record
contains `sen`, `wrong_sen`, and `pretokenized_text`.

## MultiBLiMP

Use `data/eval_parsed/multiblimp/<language>/<file>.jsonl`. The reference inputs
use `SV-.jsonl` and `SV-P.jsonl` for `en` and `de`, plus `SP-.jsonl`,
`SP-G.jsonl`, and `SV-G.jsonl` for `ru`. Expected totals are 770 (`en`), 2,298
(`de`), and 3,832 (`ru`).

Each record contains `sen`, `wrong_sen`, `phenomenon`, `pretokenized_text`,
`has_attractors`, `only_has_congruent_attractors`, and
`only_has_incongruent_attractors`. The figure partition uses
`has_attractors=false` for linear items and `has_attractors=true` for
hierarchical items.

## JBLiMP

The evaluator loads all 331 validated pairs from the Hugging Face `train` split;
no local files are required.
