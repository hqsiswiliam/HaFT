# Training reference and model formats

The `haft/` package, `training/models.py`, `training/sft.py` and `training/grpo.py`
come from the existing development repository. Source hashes and commit IDs
are recorded in `docs/provenance/source_manifest.json`. The public package, method
flag and power argument use `haft`. Old adapter configuration field names are
converted when loading; new configurations use the public names.

The effective update uses the signed `weight.pow(k)` multiplied elementwise
by the learned low-rank product. The main paper setting uses no extra
normalization of that weight power. No absolute value is added.

## Environment

Use a dedicated environment for the reference training configuration:

```bash
pip install -r requirements/training-reference.txt
```

Distributed runs additionally require a compatible DeepSpeed installation.
Prepare the data for your task as described in [data setup](DATASETS.md).
Optional FlashAttention and gated model/tokenizer access are environment-specific.
The requirements list the dependency versions from the reference training
environment. Distributed runs require a compatible CUDA and DeepSpeed
installation.

### Verified release checks

The SFT training entry point passed a single-GPU smoke test with a tiny Llama
model on an RTX 4090 and an RTX A5000. Both runs completed training and
validation, saved and reloaded the adapter, and exported a merged model whose
reloaded logits matched the adapted model. The RTX 4090 run used eight examples
from the historical SFT split, and the RTX A5000 run used eight synthetic examples.
After the release cleanup, the RTX 4090 also passed short runs for downstream
SFT, full fine-tuning and mathematical RLVR, including final RLVR adapter
export. An adapter saved before the cleanup exported with unchanged logits.
Full distributed training and paper-scale benchmark reproduction require
separate runs.
Credentials belong in environment variables, never in committed files.
`HG_AUTH_TOKEN` is the historical model-loader token variable.

A tokenizer without a chat template needs the exact experiment tokenizer:
set `TOKENIZER_PATH` to that saved tokenizer. No cross-family template is
automatically invented.

## SFT

```bash
MODEL=meta-llama/Llama-3.1-8B SEED=36 METHOD=haft bash scripts/train_sft.sh
MODEL=meta-llama/Llama-3.1-8B SEED=36 METHOD=fft bash scripts/train_sft.sh
```

The paper settings are three epochs; per-device batch 4; accumulation 1;
maximum length 2,048; cosine scheduling; warmup ratio 0.1; weight decay 0.01;
HaFT rank 32 and power 2; learning rate 1e-3 for HaFT and 1e-5 for FFT.
Repeat with seeds 36, 3407 and 12345.

The reference trainer uses sequence packing. TRL warns when packing is used
without FlashAttention 2. Set `--flashattn` in a compatible environment for
packed training with attention boundaries between examples.

The released loader points `sft_inst` to the one materialized historical SFT
corpus. The differently formatted source files in `sft_inst` and `sft_llama3`
were verified to have identical parsed records.

## Downstream commonsense

| Model | HaFT rank | HaFT learning rate |
| --- | ---: | ---: |
| Llama-3.1-8B | 32 | 5e-3 |
| Llama-3.2-3B | 32 | 2e-3 |
| Llama-2-13B | 32 | 2e-3 |
| Mistral-7B-v0.3 | 16 | 8e-3 |
| Qwen3-8B-Base | 16 | 5e-3 |
| Qwen3-14B-Base | 16 | 5e-3 |

```bash
MODEL=meta-llama/Llama-3.1-8B RANK=32 LR=5e-3 SEED=36 \
  bash scripts/train_commonsense.sh
```

The launcher uses four processes × eight examples/device × accumulation one,
giving global batch 32, three epochs and maximum length 1,024. Set the device
batch/accumulation explicitly if changing GPU count. This global-batch
interpretation of the manuscript should be reconciled with the original runs.
FFT learning rates must come from the corresponding original model run;
the HaFT tuning table is not an FFT hyperparameter table.

## RLVR

```bash
MODEL=meta-llama/Llama-3.1-8B bash scripts/train_rlvr_reference.sh
```

The reference launcher selects the exact 1,736-row subset, seed 36, rank 32,
power 2, no extra power normalization, learning rate 1e-4, one epoch,
temperature 1.1, top-p 0.95, eight generations, KL coefficient 0.1,
prompt/completion lengths 768/384 and gradient-clipping threshold 0.3.
Use `DS_CONFIG=configs/deepspeed/...json` when a matching distributed setup is required.
The default reference command uses eight processes: in TRL 0.19.1, the
generation batch must be divisible by the eight responses per prompt.
Four processes × batch one × accumulation one do not meet that constraint.
The exact configuration underlying any four-GPU historical runs is not yet
identified. The release adds an explicit `--beta` option; the source trainer
previously inherited TRL's default KL coefficient, so this is not evidence that
historical runs used the manuscript's value of 0.1.

The RLVR launcher documents a reference configuration. Its training prompt
and correctness-plus-format reward are defined in `training/grpo.py`.
Two-shot prompting is used in the released MATH-500 evaluation. The exact
configuration for each historical RLVR result remains to be verified.

The RLVR recipe and its locally prepared data cover mathematical reasoning. IFEval
remains the evaluation for the instruction-following SFT recipe.

## Model files and evaluation

The evaluators accept standard Hugging Face model directories. Export a
HaFT checkpoint in the training environment using the same base model that
was used for training:

```bash
python -m tools.merge_haft --base-model "$BASE_MODEL" \
  --adapter /path/to/checkpoint --output outputs/merged-model
```

For instruction following, use a `checkpoint-*` directory under
`outputs/sft/`. For downstream training, look under
`outputs/commonsense_train/`. For RLVR, use the final run directory under
`outputs/rlvr/`. In each case, the directory contains
`adapter_config.json` and `adapter_model.bin`. The exporter uses the saved
adapter configuration and prefers the checkpoint tokenizer when present.
Use `--tokenizer` to supply the experiment tokenizer explicitly.

For full fine-tuning, pass the resulting Hugging Face model directory
directly to the evaluator. For a historical full HaFT state dictionary, use:

```bash
python -m tools.merge_haft --base-model /path/to/base \
  --state /path/to/pytorch_model.bin --rank 32 --power 2 \
  --output outputs/merged-model
```

The full-state path requires all expected weights to match. See
[evaluation protocols](EVALUATION.md) for command and scoring details.

The release supports HaFT and full fine-tuning. HaFT preserves the A/B
checkpoint format and accepts the legacy names for power and normalization
when loading existing HaFT adapters.

The unit tests also cover the signed update and merge algebra for powers 1 through 4.
