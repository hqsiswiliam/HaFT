# Third-party notices and source attribution

## Code

The `haft` implementation includes code derived from Hugging Face PEFT.
Existing copyright and Apache-2.0 headers are retained. The Apache-2.0 text is
included in `LICENSES/Apache-2.0.txt`.

`haft/tuners/lora.py` also contains code derived from
[Microsoft LoRA](https://github.com/microsoft/LoRA). Its copyright notice and
MIT license are included in [LICENSES/MIT-LoRA.txt](../LICENSES/MIT-LoRA.txt).

IFEval evaluation depends on
[EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
Commonsense data formatting and scoring follow
[LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters).
Symbolic answer checking uses
[Math-Verify](https://github.com/huggingface/Math-Verify).
Dependencies retain their upstream licenses.

The original HaFT code is licensed under [Apache-2.0](../LICENSE).
Third-party components retain their upstream copyright notices and license
terms. The source manifest records the provenance of derived files.

## Datasets

The repository provides preparation scripts and reference hashes. Data are
obtained from upstream or supplied locally. Processed records retain their source rights and attribution. Compression,
selection, formatting and filtering do not make source data subject to a
different blanket code license.

| Source | Upstream terms reported at inspection |
| --- | --- |
| [Alpaca / Stanford](https://huggingface.co/datasets/tatsu-lab/alpaca) | CC BY-NC 4.0 |
| [GPTeacher / teknium](https://huggingface.co/datasets/teknium/GPTeacher-General-Instruct) | MIT |
| [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca) | MIT |
| [Dolly / Databricks](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |
| [Open-Platypus / garage-bAInd](https://huggingface.co/datasets/garage-bAInd/Open-Platypus) | Multiple constituent datasets; consult its source/license table, including non-commercial terms |
| [MATH mirror](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval) | Dataset card reports MIT; retain MATH's original attribution |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Evaluation subset of MATH; no standalone license field returned by the inspected card |
| [IFEval / Google](https://huggingface.co/datasets/google/IFEval) | Apache-2.0 |

`upstream_dataset_metadata.json` preserves the inspected source-card metadata
and current revision identifiers. Those revisions are retrieval evidence,
not a claim about the original historical download revisions.

The SFT transformations are described in `DATASETS.md`. In particular, the
mixture includes non-commercial material and share-alike source terms; it must
not be described as uniformly MIT-licensed or unrestricted commercial data.

The eight commonsense tasks retain the terms and attribution of their original
datasets: BoolQ, PIQA, Social IQa, HellaSwag, WinoGrande, ARC and OpenBookQA.
The Apache-2.0 license of the LLM-Adapters code is not a substitute for the
individual datasets' terms. Consult the original sources linked by the
[LLM-Adapters dataset release](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset).
