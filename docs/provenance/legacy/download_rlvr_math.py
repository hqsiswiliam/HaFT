"""Download MATH (Hendrycks) train split and convert to {question, answer} jsonl.

Uses HF mirror via .env (HF_ENDPOINT, HF_TOKEN). Drops samples without a
\\boxed{...} in the solution so we always have a clean ground-truth string.
"""
import argparse
import json
import os
import re

from dotenv import load_dotenv

load_dotenv(".env")
# .env may already set these, but be defensive:
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset


BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def extract_boxed(text):
    matches = BOXED_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_file/rlvr/rlvr_math.jsonl")
    ap.add_argument("--dataset", default="DigitalLearningGmbH/MATH-lighteval",
                    help="HF dataset id. Default mirrors the canonical Hendrycks MATH.")
    ap.add_argument("--split", default="train")
    ap.add_argument("--levels", default="1,2,3,4,5",
                    help="Comma-separated MATH levels to keep (1-5). Default keeps all.")
    ap.add_argument("--max_samples", type=int, default=-1)
    args = ap.parse_args()

    levels_keep = {f"Level {x.strip()}" for x in args.levels.split(",") if x.strip()}

    print(f"[info] loading {args.dataset}:{args.split}")
    ds = load_dataset(args.dataset, split=args.split)
    print(f"[info] columns: {ds.column_names}")
    print(f"[info] raw size: {len(ds)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    kept, dropped_no_box, dropped_level = 0, 0, 0
    with open(args.out, "w", encoding="utf-8") as f:
        for row in ds:
            level = row.get("level", "")
            if levels_keep and level and level not in levels_keep:
                dropped_level += 1
                continue
            problem = row.get("problem") or row.get("question") or ""
            solution = row.get("solution") or row.get("answer") or ""
            ans = extract_boxed(solution)
            if not ans:
                # some splits already store the bare answer
                if isinstance(solution, str) and len(solution) < 50 and solution.strip():
                    ans = solution.strip()
                else:
                    dropped_no_box += 1
                    continue
            f.write(json.dumps({
                "question": problem,
                "answer": ans,
                "level": level,
                "type": row.get("type", ""),
            }, ensure_ascii=False) + "\n")
            kept += 1
            if 0 < args.max_samples <= kept:
                break

    print(f"[done] kept={kept} dropped_no_box={dropped_no_box} dropped_level={dropped_level}")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
