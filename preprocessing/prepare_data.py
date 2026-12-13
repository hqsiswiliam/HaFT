"""Build and verify commonsense or RLVR data for the training and evaluation commands."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from preprocessing.common import ROOT, manifest, read_rows, verify_records
from preprocessing.materialize import write_split
from preprocessing.split_commonsense import split_rows


LLM_ADAPTERS_REVISION = "816657208af4db747803f87ba40a4c71383fed7a"
LLM_ADAPTERS = f"https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/{LLM_ADAPTERS_REVISION}"
COMMONSENSE_TRAIN_SHA256 = "4651a3e707fbe28be03f486f96fcf57f8c38b2173f3e38812003108970793ac8"


def commonsense_rows(entries, source_root):
    def load(relative_path, expected_hash=None):
        if source_root:
            content = (source_root / relative_path).read_bytes()
        else:
            print(f"Fetching LLM-Adapters: {relative_path}", flush=True)
            with urlopen(f"{LLM_ADAPTERS}/{relative_path}", timeout=120) as response:
                content = response.read()
        if expected_hash and not source_root and hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError(f"Unexpected source hash for {relative_path}")
        return json.loads(content)

    train, validation = split_rows(load("ft-training_set/commonsense_170k.json", COMMONSENSE_TRAIN_SHA256))
    yield entries["data/commonsense/train.jsonl.gz"], train
    yield entries["data/commonsense/validation.jsonl.gz"], validation
    for path, entry in entries.items():
        if path.startswith("data/evaluation/commonsense/"):
            folder = Path(entry["materialize_as"]).parent.name
            yield entry, load(f"dataset/{folder}/test.json")


def rlvr_rows(entries, train_path, test_path):
    from preprocessing.build_rlvr import select_indices
    from preprocessing.download_math import format_training_rows, read_math_rows

    raw_train = read_math_rows(train_path)
    if raw_train and {"question", "answer", "level", "type"} == raw_train[0].keys():
        parent = raw_train
    else:
        parent = list(format_training_rows(raw_train, {"Level 1", "Level 2", "Level 3"}))
    yield entries["data/rlvr/rlvr_math_l123.jsonl"], parent
    yield entries["data/rlvr/rlvr_math_l123_gold50.jsonl"], [parent[i] for i in select_indices(len(parent))]
    eval_rows = [
        {"question": row.get("question") or row["problem"], "answer": str(row["answer"]),
         "level": row["level"], "source": "MATH-500"}
        for row in read_math_rows(test_path)
    ]
    yield entries["data/evaluation/math500.jsonl"], eval_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    common = tasks.add_parser("commonsense")
    common.add_argument("--source-root", type=Path, help="Local checkout of the pinned LLM-Adapters source")
    rlvr = tasks.add_parser("rlvr")
    rlvr.add_argument("--math-train", type=Path, required=True, help="Locally obtained MATH training split")
    rlvr.add_argument("--math500", type=Path, required=True, help="Locally obtained MATH-500 evaluation data")
    for command in (common, rlvr):
        command.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    entries = {entry["path"]: entry for entry in manifest()}
    if args.task == "commonsense":
        datasets = commonsense_rows(entries, args.source_root)
    else:
        datasets = rlvr_rows(entries, args.math_train, args.math500)
    try:
        verified = []
        for entry, rows in datasets:
            verify_records(entry, rows)
            destination = args.output_root / entry["materialize_as"]
            destinations = [destination]
            if destination.name == "validation.json":
                destinations.append(destination.with_name("test.json"))
            for existing in destinations:
                if existing.exists() and read_rows(existing) != rows:
                    raise ValueError(f"Existing file differs. Choose a new --output-root: {existing}")
            verified.append((destination, rows))
        for destination, rows in verified:
            write_split(destination, rows)
            print(f"Verified {len(rows)} records: {destination}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    main()
