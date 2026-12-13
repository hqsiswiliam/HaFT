"""Apply the historical seed-58 shuffle and hold out the final 120 rows."""
import argparse
import random
from pathlib import Path

from preprocessing.common import ROOT, manifest, read_rows, verify_records
from preprocessing.materialize import write_checked


def split_rows(rows):
    rows = list(rows)
    random.Random(58).shuffle(rows)
    return rows[:-120], rows[-120:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Original LLM-Adapters commonsense_170k.json (170,420 records)")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/commonsense_rebuild")
    args = parser.parse_args()
    rows = read_rows(args.input)
    if len(rows) != 170420:
        raise ValueError("Expected 170,420 original records.")
    train, validation = split_rows(rows)
    entries = {entry["path"]: entry for entry in manifest()}
    verify_records(entries["data/commonsense/train.jsonl.gz"], train)
    verify_records(entries["data/commonsense/validation.jsonl.gz"], validation)
    for name, records in [("train", train), ("validation", validation)]:
        write_checked(args.output / f"{name}.json", records)
    print("Verified 170,300 training and 120 validation records.")


if __name__ == "__main__":
    main()
