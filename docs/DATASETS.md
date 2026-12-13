# Datasets and construction

The repository tracks preparation code and reference metadata. Each command
prepares the full split for its task under `data_file/`, which Git ignores.
Use upstream data under its own terms. Hugging Face downloads use the
standard local login or `HF_TOKEN` environment variable when required.

To verify previously prepared data, run `python -m preprocessing.materialize
--verify-only`, optionally with `--task sft`, `--task commonsense`, or
`--task rlvr`. To import a locally held original snapshot, run
`python -m preprocessing.materialize --snapshot-root /path/to/snapshot`.
The snapshot root must contain the historical `data/` layout in the manifest.
For existing train and evaluation files in the prepared `data_file/` layout,
use `--source-root /path/to/experiment` instead.

`data/manifest.json` records each file's SHA-256, canonical record SHA-256,
record count, field names, source path and materialization destination.
Canonical hashes preserve record order and field values while ignoring JSON
indentation and operating-system newline differences.

## Instruction-following

The historical splits have 81,121 training and 820 validation examples,
for 81,941 retained records. Each record contains `input`, `response`,
`source`, `ans_len` and `seq_len`.

```bash
pip install -r requirements/data.txt
python -m preprocessing.build_sft
```

The command uses the pinned upstream revisions in
`upstream_dataset_metadata.json`. These revisions record the inspected source
snapshots. The original upstream revisions are unknown. A rebuild verifies both
splits against the historical hashes before writing training files. If the
pinned sources differ, supply the original inputs you have access to:

```bash
python -m preprocessing.build_sft --source-dir /path/to/raw-sources --tokenizer /path/to/original-tokenizer
```

The source directory must contain one JSON array, JSONL file, or Parquet file
for each of `alpaca`, `gpteacher`, `openorca`, `dolly`, and `platypus`,
with its original row order and fields. You can also import already prepared
historical splits with `materialize --source-root ... --task sft`.
`--allow-mismatch --output-dir outputs/sft_rebuild` explicitly saves an
alternative corpus for inspection. Treat it as a separate dataset.

| Source | Target sampling proportion | Retained train | Retained validation |
| --- | ---: | ---: | ---: |
| [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | 25% | 21,593 | 216 |
| [GPTeacher](https://huggingface.co/datasets/teknium/GPTeacher-General-Instruct) | 20% | 12,230 | 117 |
| [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca) | 30% | 27,176 | 296 |
| [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 10% | 9,072 | 80 |
| [Open-Platypus](https://huggingface.co/datasets/garage-bAInd/Open-Platypus) | 15% | 11,050 | 111 |

The target mixture is 100,000 rows, capped by each source's available size.
The manuscript reports 98,560 sampled raw rows. Retained proportions differ
from sampling targets after filtering and deduplication.

`preprocessing/build_sft.py` preserves the historical construction logic:

1. Shuffle each source with seed 42 and select up to its target count.
2. Render plain `System:`, `User:` and `Assistant:` text. Preserve OpenOrca's
   supplied system text; the helper's default is "You are a helpful assistant."
3. Remove response lines beginning with the predefined reasoning markers.
   This is a line filter, not a guarantee that every reasoning trace is removed.
4. Reject empty input/response text, responses shorter than 8 tokens or longer
   than 1,024 tokens, using the historical Llama tokenizer.
5. Deduplicate normalized prompt-response pairs using SHA-1. Normalization
   applies NFKC, whitespace normalization and lowercase conversion.
6. Randomly split with `train_test_split(test_size=0.01, random_state=42)`.
   The historical code does not request stratification.

`seq_len` describes the intended prompt-left-truncation budget. The construction
script saves the full prompt text; it does not truncate the saved string itself.
The subsequent trainer and tokenizer control actual training truncation.
The manuscript's filtering subcounts have not been independently regenerated
from historical upstream snapshots during this release.

`docs/provenance/legacy/format_llama_sft.py` preserves the original script.

Instruction following is evaluated on [IFEval](https://huggingface.co/datasets/google/IFEval).
The IFEval launcher fetches it through the evaluation harness.

## RLVR mathematics

Source: [MATH](https://github.com/hendrycks/math). Use training and evaluation
files you have obtained and may use. The canonical Hub download is currently
disabled following a [takedown notice](https://huggingface.co/datasets/hendrycks/competition_math/discussions/5).

- `data_file/rlvr/rlvr_math_l123.jsonl`: 3,472 processed problems with original labels
  `Level 1`, `Level 2` or `Level 3` and an extracted reference answer.
- `data_file/rlvr/rlvr_math_l123_gold50.jsonl`: the exact 1,736-problem training subset.
- The subset selection is
  `numpy.random.default_rng(36).permutation(3472)[:1736]`.
  Python's `random.shuffle` is not an interchangeable replacement.
- The LF-encoded historical subset SHA-256 is
  `ab0f2c34adc82a78375361d2960540fe4807a0f965cb4b28c2356082a3eb0290`.
- Selection seed 36 and training seed 36 are separate uses of a seed.

Prepare the training and MATH-500 evaluation files together:

```bash
python -m preprocessing.prepare_data rlvr --math-train /path/to/math-train.jsonl --math500 /path/to/math500.jsonl
```

The inputs can be JSON arrays, JSONL, or Parquet files. For training, supply
raw MATH records in their source order or the historical 3,472-row processed
parent. All outputs must match the historical row counts, order, and hashes.

## MATH-500

`data_file/eval/math500.jsonl` contains the 500 locally used question/answer
records derived from [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
The preparation command extracts the fields used by the paper's evaluation
and verifies their content and order against the reference hash.
The original benchmark also provides full solutions and metadata; those fields
must be obtained upstream when needed.

## Commonsense

Source: [LLM-Adapters dataset release](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/main/dataset).
The original combined corpus contains 170,420 examples.
Python `random.Random(58).shuffle` is applied to the original order, with the
last 120 records reserved for validation. The remaining 170,300 form training.

The complete training and validation splits were checked record-for-record,
including order, against the [pinned upstream file](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/816657208af4db747803f87ba40a4c71383fed7a/ft-training_set/commonsense_170k.json).
Download the combined corpus and all eight evaluation splits and verify
them against the reference hashes:

```bash
python -m preprocessing.prepare_data commonsense
```

For an existing local checkout of the pinned repository, add
`--source-root /path/to/LLM-Adapters`. The upstream training file's SHA-256 is
`4651a3e707fbe28be03f486f96fcf57f8c38b2173f3e38812003108970793ac8`.

| Task | Released evaluation count |
| --- | ---: |
| BoolQ | 3,270 |
| PIQA | 1,838 |
| Social IQa | 1,954 |
| HellaSwag | 10,042 |
| WinoGrande | 1,267 |
| ARC-Easy | 2,376 |
| ARC-Challenge | 1,172 |
| OpenBookQA | 500 |

These LLM-Adapters evaluation splits contain 22,419 examples in total. They are not all the underlying
benchmarks' official test splits. The 120-row validation set is not one of these
eight evaluations.

## Attribution and terms

The source datasets retain their own terms. The mixture includes
non-commercial and share-alike source material. See
[third-party notices](THIRD_PARTY_NOTICES.md) and the linked source dataset cards.
