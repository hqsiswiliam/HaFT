# Evaluation protocol

This document distinguishes the explicitly released protocol from what is
verified about historical runs. It does not claim that every published model
score was reproduced during packaging.

## IFEval

- Dataset: `google/IFEval`, 541 prompts, zero-shot.
- Model's chat template is applied.
- The v3 manuscript settings exposed by `scripts/eval_ifeval.sh` are sampling,
  temperature 1.0, top-p 1.0, and at most 512 new tokens.
- The launcher explicitly supplies those generation arguments so the IFEval
  task's default greedy settings cannot silently override the requested mode.
- Framework seed tuple: `0,1234,1234,1234`; these are evaluation seeds, not the
  three training seeds.
- The public launcher pins `lm_eval[ifeval]==0.4.9.1`. One historical result file
  reports task version 4.0 and a short framework hash `94b77385`; that hash was
  not resolvable in the inspected local/upstream history. No exact historical
  framework-version equivalence is claimed.

```bash
MODEL=/path/to/merged-model OUTPUT=outputs/ifeval bash scripts/eval_ifeval.sh
python -m evaluation.summarize_ifeval outputs/ifeval/MODEL/results_TIMESTAMP.json
```

Strict instruction-level accuracy is the fraction of individual constraints
satisfied. Strict prompt-level accuracy is the fraction of prompts whose
constraints are all satisfied. Loose evaluation also checks response variants
with asterisks and/or first/last lines removed. The IFEval average is the
unweighted mean of the four reported accuracies.

For a base model without a saved chat template, use the tokenizer actually used
in the corresponding experiment via `TOKENIZER=/path/to/tokenizer`. Do not
silently substitute a template from another family. The exact historical
Llama-2 system-role patch still needs to be supplied/confirmed.

**Historical distinction:** one inspected older run has `do_sample=true` in
model metadata but `do_sample=false, temperature=0.0` in its saved effective
task-generation configuration. The v3 sampling statement is therefore not
verified for all historical rows. Preserve the harness's result JSON and sample
logs when running new evaluations, including inherited generation settings.

## MATH-500

`evaluation/math_protocol.py` preserves the prompt text of
`docs/provenance/legacy/eval_math_aimos.py`:

- A header asking for step-by-step solving and a boxed final answer.
- Two fixed exemplars: `2 + 3 × 4` and `6/8`.
- The target problem followed by `Solution:`.
- No model chat template is added to this plain two-shot prompt.

Defaults: two responses/problem, temperature 0.6, top-p 0.95, maximum 1,024 new
tokens, evaluation seed 0, and maximum 2,048 input tokens. The response/input
limits and evaluation seed are inherited implementation defaults; the v3 prose
does not specify all of them. The archived evaluator strips whitespace from
stop strings, producing effective stops `Problem:` and `Problem`; that behavior
is retained. Other generation defaults may come from the supplied model.

The extractor uses the last match of the historical boxed-span regular
expression. Its nesting support is finite; it is intentionally preserved for
comparability rather than silently replaced with a different parser.
`math-verify` checks symbolic equivalence, followed by the original normalized
string comparison. The released entry point requires `math-verify`; it does
not silently reduce evaluation to string matching when the dependency is absent.

The score is:

`pass@1 = (# problems whose first generated response is correct) / (# problems)`

The second response is retained for audit and does not affect pass@1. There is
no answer reranking and no reward model guiding evaluation generation.
The historical any-of-N score is not reported by the new summary command.

```bash
python -m evaluation.math500 --model /path/to/model --output outputs/math500
python -m evaluation.math500 --score-file outputs/math500/predictions.jsonl
```

Use the same settings and tokenizer/model format for base, FFT and HaFT.
`--limit` explicitly marks a run as partial. Complete scoring requires 500 rows.

## Commonsense

`evaluation.commonsense` evaluates the eight released splits using the
LLM-Adapters-style instruction/response template, no few-shot examples,
greedy decoding and one response per example. Defaults are 100 new tokens and
1,024 input tokens, with left truncation. These limits are exposed explicitly;
their correspondence to every historical model run remains to be confirmed.

The task-specific answer labels are:

| Task | Labels |
| --- | --- |
| BoolQ | true, false |
| PIQA | solution1, solution2 |
| SIQA, ARC-Easy, ARC-Challenge, OpenBookQA | answer1, answer2, ... |
| HellaSwag | ending1, ..., ending4 |
| WinoGrande | option1, option2 |

The first case-sensitive regex match is used, as in the historical scorer.
Accuracy is the fraction matching the reference label. The overall mean gives
each of the eight tasks equal weight; missing tasks are not assigned artificial
scores. In the provided data, every reference answer must yield a valid label.

```bash
python -m evaluation.commonsense --model /path/to/model
python -m evaluation.commonsense --score-dir outputs/commonsense
```

`docs/provenance/legacy/inference.py` and `docs/provenance/legacy/commonsense_eval.py` retain the original
generation/scoring code. The historical generator could inherit a model's
generation configuration and select different prompt paths. The new command
explicitly implements the manuscript's greedy LLM-Adapters protocol; it has not
been shown to be an exact replay of all historical generation files.

## Reporting

Metric values in machine-readable summaries are fractions in [0,1]; multiply
by 100 for percentages. Keep per-example outputs, effective settings and model
identifiers alongside summaries. SFT/downstream training seeds are 36, 3407
and 12345; RLVR training uses seed 36 once. The mapping and aggregation of
historical model runs to all manuscript table entries remain an author audit item.
