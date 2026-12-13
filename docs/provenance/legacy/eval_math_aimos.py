"""Evaluate a base or HaFT-adapted causal LM on MATH-500 / AIME-2024.

Uses the same 2-shot prompt template as training/grpo.py so eval and train
distributions match.

Usage:
    python eval_math_aimos.py \
        --model /gpfs/u/.../Llama-3.2-3B \
        [--adapter_path /gpfs/u/.../results/.../checkpoint-XXX] \
        --datasets data_file/eval/math500.jsonl,data_file/eval/aime_2024.jsonl \
        --output_dir eval_out/<run_name> \
        --num_samples -1 --num_generations 4 --max_new_tokens 1024 \
        --few_shot 2

Omit --adapter_path to eval the base model.
"""
import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from math_verify import parse, verify
    HAS_MV = True
except Exception:
    HAS_MV = False


# ============================================================
# Prompt building: identical to training/grpo.py's _build_math_prompt
# ============================================================
_MATH_FEWSHOT_EXEMPLARS = [
    (
        "Problem: What is the value of $2 + 3 \\times 4$?\n"
        "Solution: Multiplication comes before addition, so $3 \\times 4 = 12$, "
        "then $2 + 12 = 14$. The final answer is $\\boxed{14}$."
    ),
    (
        "Problem: Simplify $\\frac{6}{8}$.\n"
        "Solution: Divide numerator and denominator by their gcd 2 to get "
        "$\\frac{3}{4}$. The final answer is $\\boxed{\\frac{3}{4}}$."
    ),
]


def build_math_prompt(problem, n_shot=2):
    header = (
        "Solve the following math problem step by step. "
        "Put the final answer inside \\boxed{}.\n\n"
    )
    shots = ""
    if n_shot and n_shot > 0:
        used = _MATH_FEWSHOT_EXEMPLARS[:n_shot]
        shots = "\n\n".join(used) + "\n\n"
    return f"{header}{shots}Problem: {problem}\nSolution:"


# ============================================================
# Answer extraction + verification
# ============================================================
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def extract_boxed(text):
    m = _BOXED_RE.findall(text or "")
    return m[-1].strip() if m else None


def _strip(s):
    return s.replace(" ", "").replace("\\,", "").replace("\\!", "").strip()


def is_correct(gold, pred):
    """Return True if pred matches gold. Falls back to string match if math_verify unavailable."""
    if pred is None:
        return False
    if HAS_MV:
        try:
            g = parse(f"${gold}$")
            p = parse(f"${pred}$")
            if verify(g, p):
                return True
        except Exception:
            pass
    # Fallback: exact string match after normalization
    return _strip(gold) == _strip(pred)


# ============================================================
# Dataset loading
# ============================================================
def load_dataset(path):
    """Load .jsonl. Each line has at least a problem/question and a gold answer."""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            # Try common field names.
            problem = ex.get("problem") or ex.get("question") or ex.get("Problem")
            gold = ex.get("answer") or ex.get("Answer") or ex.get("gold") or ex.get("solution")
            # AIME sometimes stores answer as int
            if gold is not None:
                gold = str(gold).strip()
            if problem is None or gold is None:
                continue
            out.append({"problem": problem, "gold": gold})
    return out


# ============================================================
# Main eval loop
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter_path", default=None)
    ap.add_argument("--datasets", required=True,
                    help="comma-separated .jsonl paths")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=-1,
                    help="-1 = full dataset")
    ap.add_argument("--num_generations", type=int, default=4,
                    help="samples per problem for pass@N")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--few_shot", type=int, default=2)
    ap.add_argument("--stop_strings", type=str, default="\n\nProblem:,\nProblem:,\n\nProblem ",
                    help="comma-separated stops (unicode_escape)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[args.dtype]

    # Load base model
    print(f"[eval] loading base model: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True,
        device_map={"": "cuda:0"},
    )
    model.eval()

    # Load HaFT adapter if provided
    if args.adapter_path:
        print(f"[eval] loading adapter: {args.adapter_path}", flush=True)
        # Try haft (fork) first, then fall back to peft
        try:
            from haft import PeftModel as _PM
            model = _PM.from_pretrained(model, args.adapter_path)
        except Exception:
            from peft import PeftModel as _PM
            model = _PM.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
        model.eval()

    # Parse stop strings
    stops = []
    for s in (args.stop_strings or "").split(","):
        s = s.strip()
        if s:
            stops.append(s.encode().decode("unicode_escape"))
    print(f"[eval] stop_strings = {stops!r}", flush=True)

    # Run each dataset
    summary = {}
    for ds_path in args.datasets.split(","):
        ds_path = ds_path.strip()
        if not ds_path:
            continue
        ds_name = os.path.basename(ds_path).replace(".jsonl", "")
        print(f"\n[eval] === {ds_name} ({ds_path}) ===", flush=True)
        data = load_dataset(ds_path)
        if args.num_samples > 0:
            data = data[:args.num_samples]
        print(f"[eval] {len(data)} problems", flush=True)

        n_correct_any = 0     # pass@N
        n_correct_first = 0   # pass@1
        n_boxed = 0           # answered
        out_path = os.path.join(args.output_dir, f"{ds_name}.jsonl")
        t0 = time.time()

        with open(out_path, "w", encoding="utf-8") as fout:
            for i, ex in enumerate(data):
                prompt = build_math_prompt(ex["problem"], n_shot=args.few_shot)
                inp = tokenizer(prompt, return_tensors="pt",
                                truncation=True, max_length=2048).to("cuda")
                gen_kw = dict(
                    max_new_tokens=args.max_new_tokens,
                    do_sample=(args.num_generations > 1 or args.temperature > 0),
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=args.top_p if args.temperature > 0 else None,
                    num_return_sequences=args.num_generations,
                    pad_token_id=tokenizer.pad_token_id,
                    tokenizer=tokenizer,  # required for stop_strings
                )
                if stops:
                    gen_kw["stop_strings"] = stops
                with torch.no_grad():
                    out = model.generate(**inp, **gen_kw)
                # Decode each generation (strip prompt tokens)
                completions = []
                in_len = inp["input_ids"].shape[1]
                for seq in out:
                    txt = tokenizer.decode(seq[in_len:], skip_special_tokens=True)
                    completions.append(txt)

                preds = [extract_boxed(c) for c in completions]
                n_boxed += sum(1 for p in preds if p is not None)
                corrects = [is_correct(ex["gold"], p) for p in preds]
                if corrects[0]:
                    n_correct_first += 1
                if any(corrects):
                    n_correct_any += 1

                fout.write(json.dumps({
                    "idx": i,
                    "problem": ex["problem"],
                    "gold": ex["gold"],
                    "completions": completions,
                    "preds": preds,
                    "corrects": corrects,
                }) + "\n")

                if (i + 1) % 10 == 0 or i == len(data) - 1:
                    elapsed = time.time() - t0
                    pass1 = n_correct_first / (i + 1)
                    passN = n_correct_any / (i + 1)
                    boxr = n_boxed / ((i + 1) * args.num_generations)
                    print(f"  [{i+1}/{len(data)}] pass@1={pass1:.3f} "
                          f"pass@{args.num_generations}={passN:.3f} boxed={boxr:.3f} "
                          f"({elapsed:.0f}s)", flush=True)

        n_total = len(data)
        summary[ds_name] = {
            "n": n_total,
            "pass@1": n_correct_first / max(1, n_total),
            f"pass@{args.num_generations}": n_correct_any / max(1, n_total),
            "boxed_rate": n_boxed / max(1, n_total * args.num_generations),
            "elapsed_s": time.time() - t0,
        }

    # Write summary
    sum_path = os.path.join(args.output_dir, "summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
