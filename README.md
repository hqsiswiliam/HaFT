<h1 align="center">HaFT · Hadamard Fine-Tuning</h1>

<p align="center"><strong>Power-law spectral decay after Hadamard division of LLM post-training updates</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11315"><img alt="arXiv 2612.11315" src="https://img.shields.io/badge/arXiv-2612.11315-B31B1B?style=flat-square&logo=arxiv"></a>
  <a href="https://hqsiswiliam.github.io/HaFT/">Interactive project page</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#instruction-following">Instruction following</a> ·
  <a href="#downstream-tasks">Downstream tasks</a> ·
  <a href="#rlvr">RLVR</a> ·
  <a href="#citation">BibTeX</a>
</p>

## Power-law decay after Hadamard division

**The singular values of post-training weight updates typically follow a power
law after Hadamard division.** We observed this across **182,930 modules in 42
pairs of pretrained and post-trained LLMs**, counting both checkpoints in each
matched module pair. We divide each update entry by the corresponding pretrained
weight raised to a power greater than one. The resulting spectra typically have
decay exponents around 3 or higher.

### Why it matters

Think of a weight update as a mixture of patterns, sorted from strongest
to weakest. A steep power law means the patterns get weaker very quickly.
For example, with an exponent of 3, the eighth pattern is only one-eighth
as strong as the fourth. A small set of strong patterns can capture most of
the change after dividing by the pretrained weight powers. HaFT learns
those patterns and uses the pretrained weights to scale them back into
an update. That is how the observed decay gives us a way to adapt a model
with fewer trainable parameters.

### What we observed in LLMs

In Figure 1, panel **d** shows how the estimated decay exponent changes
after Hadamard division across the 42 model pairs. Panel **c** shows that
the transformed updates have much lower numerical rank for powers 2–4.
Panel **e** illustrates how this decay motivates HaFT.

![Figure 1 from the paper. Numerical ranks and estimated decay exponents for raw and transformed updates across 42 LLM pairs, with an overview of HaFT.](docs/assets/paper-fig1.png)

## Hadamard Fine-Tuning

HaFT represents the transformed update with two small matrices, $A$ and
$B$. Their product is a low-rank approximation to the transformed update.

```math
W' = W_{\mathrm{pre}} + W_{\mathrm{pre}}^{[k]} \odot (AB^{\mathsf T})
```

HaFT trains the factors `A` and `B` with the pretrained weights frozen. The reference SFT recipe uses rank 32 and power 2.

## Quickstart

Use Linux, Python 3.10 and a CUDA-compatible PyTorch environment.

```bash
git clone https://github.com/hqsiswiliam/HaFT.git
cd HaFT
pip install -r requirements/training-reference.txt
export BASE_MODEL=meta-llama/Llama-3.1-8B
```

Authenticate with Hugging Face for the example model, or set `BASE_MODEL` to a
local checkpoint. Prepare the data for the experiment you want to run using
the instructions below. The
instruction-following and downstream launchers default to four GPUs.

Run training and export in the training environment. For evaluation, run
`pip install -r requirements/evaluation.txt` in a separate environment.
The export command takes the checkpoint directory containing
`adapter_config.json` and `adapter_model.bin`.

## Instruction following

Prepare the historical SFT splits from the [five upstream sources or local files](docs/DATASETS.md#instruction-following).

```bash
pip install -r requirements/data.txt
python -m preprocessing.build_sft
```

```bash
MODEL="$BASE_MODEL" bash scripts/train_sft.sh
python -m tools.merge_haft --base-model "$BASE_MODEL" --adapter /path/to/sft/checkpoint --output outputs/merged-sft
MODEL=outputs/merged-sft bash scripts/eval_ifeval.sh
```

Train on the full instruction-following SFT mixture and evaluate on IFEval.
For models requiring a separate chat tokenizer, see [training](docs/TRAINING.md)
and [IFEval](docs/EVALUATION.md#ifeval).

## Downstream tasks

```bash
python -m preprocessing.prepare_data commonsense
MODEL="$BASE_MODEL" RANK=32 LR=5e-3 bash scripts/train_commonsense.sh
python -m tools.merge_haft --base-model "$BASE_MODEL" --adapter /path/to/commonsense/checkpoint --output outputs/merged-commonsense
python -m evaluation.commonsense --model outputs/merged-commonsense
```

Train on the full commonsense split and evaluate on eight benchmarks. See the
[rank and learning rate by model](docs/TRAINING.md#downstream-commonsense).

## RLVR

Prepare the training and evaluation splits from [your local MATH files](docs/DATASETS.md#rlvr-mathematics).

```bash
python -m preprocessing.prepare_data rlvr --math-train /path/to/math-train.jsonl --math500 /path/to/math500.jsonl
MODEL="$BASE_MODEL" bash scripts/train_rlvr_reference.sh
python -m tools.merge_haft --base-model "$BASE_MODEL" --adapter /path/to/rlvr/run --output outputs/merged-rlvr
python -m evaluation.math500 --model outputs/merged-rlvr
```

The [eight-GPU reference recipe](docs/TRAINING.md#rlvr) uses all 1,736 selected
MATH training problems. Evaluate the exported model on MATH-500.

[Full-data reproduction](docs/DATASETS.md) · [Training settings and baselines](docs/TRAINING.md) · [Evaluation protocols](docs/EVALUATION.md)

### Dataset sizes

| Experiment | Training | Validation | Evaluation |
| --- | ---: | ---: | --- |
| Instruction following | 81,121 | 820 | 541 IFEval prompts |
| Commonsense reasoning | 170,300 | 120 | 22,419 examples across eight benchmarks |
| RLVR | 1,736 | none | 500 MATH-500 problems |

## License

The original HaFT code is licensed under [Apache-2.0](LICENSE). See the
[third-party notices](docs/THIRD_PARTY_NOTICES.md) for upstream code licenses
and the separate terms that apply to datasets obtained from upstream.

## Citation

<details open>
<summary><strong>BibTeX</strong></summary>

```bibtex
@misc{huang2026haft,
  title  = {Post-training {LLMs} could have parameter updates with power-law decayed spectra under {Hadamard} division},
  author = {Huang, Qiushi and Zhang, Yu and Chen, Yang and Chen, Shuhao and Hu, Haonan and Gou, Yunhao and Wu, Bo and Ko, Tom and Qian, Yuhua and Tang, Lilian and Yang, Qiang},
  year   = {2026},
  eprint = {2612.11315},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2612.11315}
}
```

</details>
