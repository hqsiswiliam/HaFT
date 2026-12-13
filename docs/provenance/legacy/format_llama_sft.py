from datasets import load_dataset
from pathlib import Path
import json, re, unicodedata, hashlib, os
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

load_dotenv('.env')

# ====== Tokenizer & 长度规则（与 collator 对齐）======
TOKENIZER_NAME_OR_PATH = os.getenv("SFT_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct")
tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME_OR_PATH, use_fast=True, token=os.getenv("HG_AUTH_TOKEN"))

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

def load_and_take(name, split, n, seed=42):
    ds = load_dataset(name, split=split)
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
ds_alpaca = load_and_take("tatsu-lab/alpaca", "train", max_samples["alpaca"])
for row in ds_alpaca:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("input",""), row.get("output",""))
    json_data.append({"input": inst, "response": out, "source": "alpaca"})

# ---------------- GPTeacher ----------------
ds_gpt = load_and_take("teknium/GPTeacher-General-Instruct", "train", max_samples["gpteacher"])
for row in ds_gpt:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("input",""), row.get("response",""))
    json_data.append({"input": inst, "response": out, "source": "gpteacher"})

# ---------------- OpenOrca ----------------
ds_orca = load_and_take("Open-Orca/OpenOrca", "train", max_samples["openorca"])
for row in ds_orca:
    inst, out = format_plain_prompt(row.get("question",""), "", row.get("response",""), row.get("system_prompt",""))
    json_data.append({"input": inst, "response": out, "source": "openorca"})

# ---------------- Dolly 15k ----------------
ds_dolly = load_and_take("databricks/databricks-dolly-15k", "train", max_samples["dolly"])
for row in ds_dolly:
    inst, out = format_plain_prompt(row.get("instruction",""), row.get("context",""), row.get("response",""))
    json_data.append({"input": inst, "response": out, "source": "dolly"})

# ---------------- Open-Platypus ----------------
ds_plat = load_and_take("garage-bAInd/Open-Platypus", "train", max_samples["platypus"])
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

# ---------------- 划分并保存 ----------------
train_data, eval_data = train_test_split(json_data, test_size=0.01, random_state=42)

out_dir = Path("data_file/sft_llama3")
out_dir.mkdir(parents=True, exist_ok=True)

with (out_dir / "train.json").open("w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with (out_dir / "validation.json").open("w", encoding="utf-8") as f:
    json.dump(eval_data, f, ensure_ascii=False, indent=2)

with (out_dir / "test.json").open("w", encoding="utf-8") as f:
    json.dump(eval_data, f, ensure_ascii=False, indent=2)

print(f"✅ 划分完成：训练集 {len(train_data)} 条，验证集 {len(eval_data)} 条，总样本 {len(json_data)}")
print(f"📊 统计：{stats}")
