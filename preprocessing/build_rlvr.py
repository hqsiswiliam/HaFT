"""Reproduce the exact 1,736-problem subset with NumPy's historical RNG."""
import argparse
from pathlib import Path

import numpy as np

from preprocessing.common import ROOT, read_rows, sha256

EXPECTED_SHA256 = "ab0f2c34adc82a78375361d2960540fe4807a0f965cb4b28c2356082a3eb0290"


def select_indices(size):
    return np.random.default_rng(36).permutation(size)[:size // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rlvr_math_l123_gold50.jsonl")
    args = parser.parse_args()
    lines = [line for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = read_rows(args.input)
    if len(rows) != 3472 or any(r["level"] not in {"Level 1", "Level 2", "Level 3"} for r in rows):
        raise ValueError("Expected the released 3,472-row MATH levels 1–3 parent dataset.")
    content = "".join(lines[i] + "\n" for i in select_indices(len(rows)))
    if sha256(content.encode("utf-8")) != EXPECTED_SHA256:
        raise ValueError("Reconstructed subset differs from the historical file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8", newline="\n")
    print(f"Verified and wrote 1,736 rows: {args.output}")


if __name__ == "__main__":
    main()
