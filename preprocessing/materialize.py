"""Verify or import local copies of the reference data."""
import argparse
import json
import tempfile
from pathlib import Path

from preprocessing.common import ROOT, manifest, read_rows, verify, verify_records


def write_checked(path, rows):
    if path.exists():
        if read_rows(path) != rows:
            raise ValueError(f"Existing file differs; choose a new --output-root: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     newline="\n", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            if path.suffix == ".json":
                json.dump(rows, handle, ensure_ascii=False, indent=2)
            else:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--snapshot-root", type=Path,
                        help="Local directory containing the original data/ snapshot")
    inputs.add_argument("--source-root", type=Path,
                        help="Local directory containing previously prepared data_file/ splits")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--task", choices=("sft", "commonsense", "rlvr"),
                        help="Limit verification or import to one training and evaluation workflow")
    args = parser.parse_args()
    for entry in manifest():
        dataset = entry["path"]
        if dataset.startswith("data/sft/"):
            task = "sft"
        elif dataset.startswith(("data/commonsense/", "data/evaluation/commonsense/")):
            task = "commonsense"
        else:
            task = "rlvr"
        if args.task and task != args.task:
            continue
        destination = args.output_root / entry["materialize_as"]
        if args.snapshot_root:
            rows = verify(entry, args.snapshot_root)
        else:
            source = args.source_root / entry["materialize_as"] if args.source_root else destination
            if not source.is_file():
                parser.error(f"Missing {source}. See docs/DATASETS.md for preparation commands.")
            rows = verify_records(entry, read_rows(source))
        if (args.snapshot_root or args.source_root) and not args.verify_only:
            write_split(destination, rows)
        print(f"OK {entry['materialize_as']}: {len(rows)} records")


def write_split(destination, rows):
    write_checked(destination, rows)
    # The historical trainer requires a test key pointing to the validation set.
    if destination.name == "validation.json":
        write_checked(destination.with_name("test.json"), rows)


if __name__ == "__main__":
    main()
