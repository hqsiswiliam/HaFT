"""Convert locally obtained MATH training data to reference question/answer JSONL."""
import argparse
import re
from pathlib import Path

from preprocessing.common import read_rows


BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def extract_boxed(text):
    matches = BOXED_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def read_math_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    return read_rows(path)


def format_training_rows(rows, levels):
    for row in rows:
        level = row.get("level", "")
        if level not in levels:
            continue
        question = row.get("problem") or row.get("question")
        solution = row.get("solution") or row.get("answer") or ""
        answer = extract_boxed(solution)
        if not answer and len(solution) < 50:
            answer = solution.strip()
        if question and answer:
            yield {"question": question, "answer": answer, "level": level,
                   "type": row.get("type", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Locally obtained raw MATH training data")
    ap.add_argument("--out", type=Path, default=Path("data_file/rlvr/rlvr_math.jsonl"))
    ap.add_argument("--levels", default="1,2,3", help="Comma-separated MATH levels to keep")
    args = ap.parse_args()

    levels_keep = {f"Level {x.strip()}" for x in args.levels.split(",") if x.strip()}

    from preprocessing.materialize import write_checked

    rows = list(format_training_rows(read_math_rows(args.input), levels_keep))
    write_checked(args.out, rows)
    print(f"Wrote {len(rows)} records to {args.out}")


if __name__ == "__main__":
    main()
