# CPOS-HG

Training code for the dissociated-vocabulary L1-to-L2 experiments in
[Once a Tree, Always a Tree? Cross-lingual Transfer of Hierarchical Generalization in Language Models](https://aclanthology.org/2026.emnlp-main.2682/)
(Yamaguchi et al., EMNLP 2026).

## Setup

The reference runs use Python 3.11.13, the PyTorch CUDA 12.8 wheel, and FP16
training. The locked environment includes PyTorch 2.10.0, Transformers 4.57.3,
Datasets 4.8.2, Tokenizers 0.22.2, Accelerate 1.13.0, and Weights & Biases
0.25.1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
then run:

```bash
uv sync --frozen
uv run --frozen wandb login
```

## Run

From the repository root:

```bash
uv run --frozen ./scripts/run_dissociate_50M.sh <L1> <RATIO> <OVERLAP> <GPU>
```

`L1` is `en`, `de`, `ru`, or `ja`; `RATIO` is `0` or `50`; and `OVERLAP` is
`full`, `no`, or `num1000`. The configuration uses seed `44`. Training data are
available on [Hugging Face](https://huggingface.co/datasets/shin0729/cpos) and
are read from `data/use`; evaluation data must follow
[the evaluation layout](src/l2lm_gpt2/evaluate/README.md).

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{yamaguchi-etal-2026-tree,
    title = "Once a Tree, Always a Tree? Cross-lingual Transfer of Hierarchical Generalization in Language Models",
    author = "Yamaguchi, Shin  and
      Taniguchi, Masaya  and
      Kuribayashi, Tatsuki  and
      Watanabe, Taro  and
      Kano, Yoshinobu",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2682/",
    doi = "10.18653/2026.emnlp-main.2682",
    pages = "60982--60998",
    ISBN = "979-8-89176-459-0",
    abstract = "Language models (LMs) often exhibit successful cross-lingual transfer through continued (pre)training, still their underlying process remains unclear. One possibility is that LMs can leverage the evidence toward language-universal principles, namely, hierarchical structure, from a source language (L1) to a new language (L2), while many other non-linguistic explanations, e.g., improved initialization of position embeddings, can be potentially possible. In this study, to quantify the cross-linguistic transferability of linguistic evidence in cross-lingual LM training, we introduce a new experimental design, namely, a cross-lingual poverty-of-stimulus (CPOS) setting that ablates how LMs' hierarchical generalization in L2 can be led by structural evidence provided in L1. We contrast counterfactual L1 and L2 learning scenarios where the L2 corpus is ambiguous between linear and hierarchical grammar rules, while the amount of positive evidence for the hierarchical rule is controlled on the L1 side. Our experimental results show that LMs can {partially}, yet not perfectly, transfer L1 structural evidence to L2{, yielding only a small but detectable hierarchical bias}, while the strength of transfer depends on language pairs. We further ablate the conditions for successful transfer, motivated by recent reports on the substantial impact of vocabulary overlap. We indeed find that vocabulary overlap is crucial even for the cross-lingual transfer of hierarchical syntactic generalization. This suggests that this also explains the language-pair-dependent tendencies in the main experiments and suggests that the transfer of linguistic evidence in continued new-language learning is only conditionally achievable."
}
```

## License

The software is released under the [MIT License](LICENSE). Datasets are not
included and remain subject to their upstream licenses.
