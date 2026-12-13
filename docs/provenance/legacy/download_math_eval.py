"""Download math eval suites and convert to a unified {question, answer} jsonl.

Sources:
  - HuggingFaceH4/MATH-500           (test, 500q)   — common RL papers report on this
  - Maxwell-Jia/AIME_2024            (~30q)         — competition-level
  - HuggingFaceH4/aime_2024          (alt, ~30q)
  - Hothan/OlympiadBench             (math_en_*)    — olympiad-level

Each source has different schema; we normalize to:
  {"question": str, "answer": str (raw GT, may include LaTeX), "level": str, "source": str}
"""
import argparse
import json
import os

from dotenv import load_dotenv

load_dotenv(".env")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset
from huggingface_hub import hf_hub_download
import pandas as pd


def _write(rows, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] {out_path}  ({len(rows)} rows)")


def _read_parquet_or_jsonl(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path).to_dict(orient="records")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dl_math500(out):
    # Bypass `datasets` for tiny eval files: pull the parquet directly via HF mirror.
    candidates = [
        ("HuggingFaceH4/MATH-500", "test.jsonl"),
        ("HuggingFaceH4/MATH-500", "data/test-00000-of-00001.parquet"),
    ]
    last_exc = None
    for repo, fname in candidates:
        try:
            local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
            rows_raw = _read_parquet_or_jsonl(local)
            rows = []
            for r in rows_raw:
                q = r.get("problem") or r.get("question") or ""
                a = r.get("answer") or ""
                if not a and r.get("solution"):
                    import re
                    m = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r["solution"])
                    a = m[-1].strip() if m else ""
                if not a:
                    continue
                rows.append({"question": q, "answer": str(a),
                             "level": str(r.get("level", "")), "source": repo})
            _write(rows, out)
            return
        except Exception as e:
            last_exc = e
            print(f"[warn] {repo}:{fname} failed: {e}")
    raise RuntimeError(f"All MATH-500 sources failed; last={last_exc}")


def dl_aime2024(out):
    candidates = [
        ("Maxwell-Jia/AIME_2024", "train.parquet"),
        ("Maxwell-Jia/AIME_2024", "data/train-00000-of-00001.parquet"),
        ("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet"),
    ]
    last_exc = None
    for repo, fname in candidates:
        try:
            local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
            rows_raw = _read_parquet_or_jsonl(local)
            rows = []
            for r in rows_raw:
                q = r.get("Problem") or r.get("problem") or r.get("question") or ""
                a = r.get("Answer") or r.get("answer") or ""
                rows.append({"question": q, "answer": str(a), "level": "AIME", "source": repo})
            _write(rows, out)
            return
        except Exception as e:
            last_exc = e
            print(f"[warn] {repo}:{fname} failed: {e}")
    raise RuntimeError(f"All AIME sources failed; last={last_exc}")


def dl_olympiad(out):
    # OlympiadBench math_en split: try common parquet paths.
    candidates = [
        ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP/test.parquet"),
        ("Hothan/OlympiadBench", "data/OE_TO_maths_en_COMP-test.parquet"),
    ]
    last_exc = None
    for repo, fname in candidates:
        try:
            local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
            rows_raw = _read_parquet_or_jsonl(local)
            rows = []
            for r in rows_raw:
                q = r.get("question") or ""
                a = r.get("final_answer") or r.get("solution") or ""
                if isinstance(a, list):
                    a = a[0] if a else ""
                rows.append({"question": q, "answer": str(a),
                             "level": "olympiad", "source": "OlympiadBench"})
            _write(rows, out)
            return
        except Exception as e:
            last_exc = e
            print(f"[warn] {repo}:{fname} failed: {e}")
    raise RuntimeError(f"All Olympiad sources failed; last={last_exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data_file/eval")
    ap.add_argument("--skip_olympiad", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dl_math500(os.path.join(args.out_dir, "math500.jsonl"))
    try:
        dl_aime2024(os.path.join(args.out_dir, "aime_2024.jsonl"))
    except Exception as e:
        print(f"[skip] AIME: {e}")
    if not args.skip_olympiad:
        try:
            dl_olympiad(os.path.join(args.out_dir, "olympiad_math_en.jsonl"))
        except Exception as e:
            print(f"[skip] Olympiad: {e}")


if __name__ == "__main__":
    main()
