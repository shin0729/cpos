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
    ISBN = "979-8-89176-459-0"
}
```

The full BibTeX entry, including the abstract, is available in
[CITATION.bib](CITATION.bib).

## License

The software is released under the [MIT License](LICENSE). Datasets are not
included and remain subject to their upstream licenses.
