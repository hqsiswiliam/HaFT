from datasets import load_dataset
from math import ceil
from pathlib import Path
import json, re, unicodedata, hashlib, os
import numpy as np
from dotenv import load_dotenv
from transformers import AutoTokenizer
from preprocessing.common import ROOT, manifest, read_rows, verify_records
from preprocessing.materialize import write_split

load_dotenv('.env')
import argparse
parser = argparse.ArgumentParser(description="Rebuild the historical five-source SFT corpus.")
parser.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
parser.add_argument("--output-dir", type=Path, default=ROOT / "data_file/sft_llama3")
parser.add_argument("--source-dir", type=Path,
                    help="Use local raw alpaca, gpteacher, openorca, dolly and platypus files")
parser.add_argument("--allow-mismatch", action="store_true",
                    help="Write a new reconstruction even if it differs from the historical split")
args = parser.parse_args()

# ====== Tokenizer & 长度规则（与 collator 对齐）======
TOKENIZER_NAME_OR_PATH = args.tokenizer
tok = AutoTokenizer.from_pretrained(
    TOKENIZER_NAME_OR_PATH, use_fast=True, token=os.getenv("HF_TOKEN") or os.getenv("HG_AUTH_TOKEN"))

MAX_SEQ_LEN = int(os.getenv("SFT_MAX_SEQ_LEN", "1024"))
MIN_ANS_TOK = int(os.getenv("SFT_MIN_ANS_TOK", "8"))

# -------- 普通模板（无任何专用特殊 token；不添加 BOS/EOS）--------
UNIFIED_SYSTEM = "You are a helpful assistant."
PLAIN_SYS_TPL = "System: {sys}\n\n"
PLAIN_USER_TPL = "User: {user}\n\n"
PLAIN_ASSISTANT_HEAD = "Assistant: "

# 去掉简单 COT 提示
_COT_RE = re.compile(
    r'^\s*(Step\s*\d+|Steps|Explanation|Reasoning|Let\'?s think step by step|Thoughts)\b',
    re.IGNORECASE
)
def strip_cot(text: str) -> str:
    lines = (text or "").splitlines()
    keep = [ln for ln in lines if not _COT_RE.match(ln)]
    return "\n".join(keep).strip()

def format_plain_prompt(instruction, input_text="", output="", system_prompt=UNIFIED_SYSTEM):
    """不添加任何 BOS/EOS；只拼出普通 System/User/Assistant 模板"""
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    sys_block = PLAIN_SYS_TPL.format(sys=system_prompt)

    user_text = instruction if not input_text else f"{instruction}\n\n{input_text}"
    user_block = PLAIN_USER_TPL.format(user=user_text)

    rendered_input = f"{sys_block}{user_block}{PLAIN_ASSISTANT_HEAD}"
    resp_clean = strip_cot(output or "")
    rendered_response = resp_clean  # ★ 不再附加 EOS 或 <|eot_id|>
    return rendered_input, rendered_response

# ==== 长度计算：左截断 prompt、保留完整答案 ====
def _tok_len(s: str) -> int:
    return int(tok(s, add_special_tokens=False, return_length=True)["length"][0])

def compute_len_fields(inp: str, resp_text: str) -> tuple[int, int, str]:
    """
    返回 (ans_len, seq_len, drop_reason)
    不再假设答案里包含 EOS；直接用答案文本长度。
    """
    La = _tok_len(resp_text)
    if La < MIN_ANS_TOK:
        return La, La, "short"
    if La > MAX_SEQ_LEN:
        return La, La, "long"
    Lp = _tok_len(inp)
    keep_prompt = max(0, MAX_SEQ_LEN - La)
    seq_len = min(Lp, keep_prompt) + La
    return La, seq_len, ""

# ---- 校验：答案非空即可（不依赖 EOS/EOT）----
def valid(sample):
    body = (sample["response"] or "").strip()
    return sample["input"].strip() and body

# ---------------- sampling config (100k total) ----------------
target_total = 100_000
weights = {
    "openorca": 0.30,
    "alpaca":   0.25,
    "gpteacher":0.20,
    "platypus": 0.15,
    "dolly":    0.10,
}
max_samples = {k: int(round(v * target_total)) for k, v in weights.items()}
diff = target_total - sum(max_samples.values())
if diff != 0:
    last = list(max_samples.keys())[-1]
    max_samples[last] += diff

revisions = {
    item["id"]: item["sha"]
    for item in json.loads((ROOT / "docs/upstream_dataset_metadata.json").read_text(encoding="utf-8"))
}


def load_and_take(name, source, n, seed=42):
    if args.source_dir:
        matches = [args.source_dir / f"{source}{suffix}" for suffix in (".json", ".jsonl", ".parquet")]
        files = [path for path in matches if path.is_file()]
        if len(files) != 1:
            raise ValueError(f"Expected one local JSON, JSONL, or Parquet file for {source}.")
        path = files[0]
        if path.suffix == ".parquet":
            ds = load_dataset("parquet", data_files=str(path), split="train")
        else:
            from datasets import Dataset

            ds = Dataset.from_list(read_rows(path))
    else:
        ds = load_dataset(name, split="train", revision=revisions[name])
    n = min(n, len(ds))
    return ds.shuffle(seed=seed).select(range(n))

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def fingerprint(sample) -> str:
    key = norm(sample["input"]) + "\n###\n" + norm(sample["response"])
    return hashlib.sha1(key.encode("utf-8")).hexdigest()

json_data = []

# ---------------- Alpaca ----------------
ds_alpaca = load_and_take("tatsu-lab/alpaca", "alpaca", max_samples["alpaca"])
for row in ds_alpaca:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("input",""), row.get("output",""))
    json_data.append({"input": inst, "response": out, "source": "alpaca"})

# ---------------- GPTeacher ----------------
ds_gpt = load_and_take("teknium/GPTeacher-General-Instruct", "gpteacher", max_samples["gpteacher"])
for row in ds_gpt:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("input",""), row.get("response",""))
    json_data.append({"input": inst, "response": out, "source": "gpteacher"})

# ---------------- OpenOrca ----------------
ds_orca = load_and_take("Open-Orca/OpenOrca", "openorca", max_samples["openorca"])
for row in ds_orca:
    inst, out = format_plain_prompt(row.get("question",""), "", row.get("response",""), row.get("system_prompt",""))
    json_data.append({"input": inst, "response": out, "source": "openorca"})

# ---------------- Dolly 15k ----------------
ds_dolly = load_and_take("databricks/databricks-dolly-15k", "dolly", max_samples["dolly"])
for row in ds_dolly:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("context",""), row.get("response",""))
    json_data.append({"input": inst, "response": out, "source": "dolly"})

# ---------------- Open-Platypus ----------------
ds_plat = load_and_take("garage-bAInd/Open-Platypus", "platypus", max_samples["platypus"])
for row in ds_plat:
    q = row.get("instruction") or row.get("input") or ""
    a = row.get("response") or row.get("output") or row.get("answer") or ""
    inst, out = format_plain_prompt(row.get("instruction"), row.get("input"), a)
    json_data.append({"input": inst, "response": out, "source": "platypus"})

# ---------------- 过滤 & 去重 & 计算 ans_len/seq_len ----------------
seen = set()
deduped = []
stats = {"kept": 0, "drop_short": 0, "drop_long": 0, "dup": 0}

for s in json_data:
    if not valid(s):
        continue
    # 去重（基于规范化 input+response）
    fp = fingerprint(s)
    if fp in seen:
        stats["dup"] += 1
        continue
    # 计算长度并按规则过滤
    ans_len, seq_len, reason = compute_len_fields(s["input"], s["response"])
    if reason == "short":
        stats["drop_short"] += 1
        continue
    if reason == "long":
        stats["drop_long"] += 1
        continue
    s["ans_len"] = int(ans_len)
    s["seq_len"] = int(seq_len)
    seen.add(fp)
    deduped.append(s)
    stats["kept"] += 1

json_data = deduped

# Match the historical sklearn shuffled split, including the order within each split.
if len(json_data) < 2:
    parser.error("At least two usable records are needed after filtering.")
indices = np.random.RandomState(42).permutation(len(json_data))
validation_count = ceil(0.01 * len(json_data))
train_data = [json_data[index] for index in indices[validation_count:]]
eval_data = [json_data[index] for index in indices[:validation_count]]

entries = {entry["path"]: entry for entry in manifest()}
splits = {"train": train_data, "validation": eval_data}
mismatches = []
for name, rows in splits.items():
    try:
        verify_records(entries[f"data/sft/{name}.jsonl.gz"], rows)
    except ValueError as error:
        mismatches.append(str(error))
if mismatches and not args.allow_mismatch:
    parser.exit(1, "\n".join(mismatches) + "\n"
                "Supply historical inputs or use --allow-mismatch for a new reconstruction.\n")
for message in mismatches:
    print(f"Warning: {message}")
for name, rows in splits.items():
    write_split(args.output_dir / f"{name}.json", rows)
print(f"Saved {len(train_data)} training and {len(eval_data)} validation records. {stats}")
if not mismatches:
    print("Exact historical records and order verified.")
