"""Evaluate a (possibly HaFT adapted) causal LM on math benchmarks.

Usage:
    python example_scripts/eval_math.py \
        --model meta-llama/Llama-3.2-3B \
        --adapter_path /mnt/.../grpo_results/.../checkpoint-XXX \
        --datasets data_file/eval/math500.jsonl,data_file/eval/aime_2024.jsonl \
        --output_dir eval_out/<run_name> \
        --num_samples -1 --num_generations 4 --max_new_tokens 1024

If --adapter_path is empty, evaluates the base model (zero-shot reference).
"""
import argparse
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
load_dotenv(".env")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from math_verify import parse, verify
    HAS_MV = True
except Exception:
    HAS_MV = False


_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
PROMPT = "Solve the following math problem step by step. Put the final answer inside \\boxed{{}}.\n\nProblem: {problem}\n\nSolution:"


def extract_boxed(text):
    m = _BOXED_RE.findall(text or "")
    return m[-1].strip() if m else None


def _strip(s):
    return s.replace(" ", "").replace("\\,", "").replace("\\!", "").strip()


def is_correct(completion, gt):
    if HAS_MV:
        try:
            gold = parse(f"\\boxed{{{gt}}}")
            cand = parse(completion)
            if verify(gold, cand):
                return True
        except Exception:
            pass
    pred = extract_boxed(completion)
    if pred is None:
        return False
    return _strip(pred) == _strip(gt) or _strip(pred).lstrip("0") == _strip(gt).lstrip("0")


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def attach_haft_adapter(base_model, adapter_path):
    """The repo's HaFT save format stores adapter+config under adapter_path."""
    sys.path.insert(0, ".")
    from haft import LoraConfig, get_peft_model, PeftModel  # type: ignore
    # Try repo's own loader
    cfg = LoraConfig.from_pretrained(adapter_path)
    model = get_peft_model(base_model, cfg)
    # Restore weights
    state_path = os.path.join(adapter_path, "adapter_model.bin")
    if not os.path.exists(state_path):
        # newer save_incremental_only may use a different name
        for name in os.listdir(adapter_path):
            if name.endswith(".bin") or name.endswith(".pt"):
                state_path = os.path.join(adapter_path, name); break
    sd = torch.load(state_path, map_location="cpu")
    # The HaFT incremental saver flattens ParameterDict entries
    # (`lora_A.default` -> `lora_A`). Re-add the `.default` suffix when keys
    # don't already match the model's parameter names.
    model_keys = set(model.state_dict().keys())
    fixed = {}
    rename_count = 0
    for k, v in sd.items():
        if k in model_keys:
            fixed[k] = v
        else:
            for suffix in ("lora_A", "lora_B", "lora_C", "lora_D",
                           "lora_R", "m1", "m2",
                           "lora_embedding_A", "lora_embedding_B",
                           "lora_embedding_C", "lora_embedding_D"):
                if k.endswith("." + suffix):
                    candidate = k + ".default"
                    if candidate in model_keys:
                        fixed[candidate] = v
                        rename_count += 1
                        break
            else:
                fixed[k] = v  # leave as-is; load_state_dict will report it
    missing, unexpected = model.load_state_dict(fixed, strict=False)
    print(f"[adapter] loaded {state_path}; renamed={rename_count} "
          f"missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"[adapter] sample missing: {missing[:3]}")
    if unexpected:
        print(f"[adapter] sample unexpected: {unexpected[:3]}")

    # Fold the adapter into the base weights (W += W^s * A@B). Eliminates
    # the per-forward HaFT overhead so eval runs at base-model speed.
    # NOTE: the repo's own .merge() has a bug — it only sets self.merged=True
    # when r_cd>0, leaving the delta path active (which then double-counts).
    # We manually set the merged flag and disable the adapter forward path.
    print("[adapter] merging adapter into base weights for fast inference...")
    import torch as _torch
    n_merged = 0
    for module in model.modules():
        if not hasattr(module, "merged"):
            continue
        if not hasattr(module, "lora_A"):
            continue
        adapter = getattr(module, "active_adapter", "default")
        if adapter not in module.lora_A:
            continue
        if module.merged:
            continue
        with _torch.no_grad():
            A = module.lora_A[adapter].to(module.weight.dtype)
            B = module.lora_B[adapter].to(module.weight.dtype)
            # HaFT delta: W' = W + W^s * (A @ B)^T  (T because lora_B has shape (out, r))
            prod_AB = _torch.mm(A.T, B.T)  # (in, out)
            delta = module.weight.pow(module.haft) * prod_AB.T  # (out, in) elementwise
            module.weight.data.add_(delta)
        module.merged = True
        n_merged += 1
    print(f"[adapter] merged {n_merged} layers (manual, bypass buggy module.merge())")
    # With self.merged=True and r_cd=0, the forward path falls through to
    # `result = F.linear(self.weight, x)` (line ~891 in tuners/lora.py),
    # which is the plain base-model forward at full speed.
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local path of BASE model")
    ap.add_argument("--adapter_path", default="", help="HaFT checkpoint dir (optional)")
    ap.add_argument("--datasets", required=True, help="Comma-separated jsonl paths")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=-1, help="-1 = all")
    ap.add_argument("--num_generations", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apply_chat_template", action="store_true")
    ap.add_argument("--enable_thinking", action="store_true",
                    help="Pass enable_thinking=True to apply_chat_template (Qwen3 thinking mode)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[info] loading base model {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    )
    if args.adapter_path:
        model = attach_haft_adapter(model, args.adapter_path)
    model.eval()

    summary = {}
    for ds_path in args.datasets.split(","):
        ds_path = ds_path.strip()
        if not ds_path:
            continue
        rows = load_jsonl(ds_path)
        if args.num_samples > 0:
            rows = rows[:args.num_samples]
        ds_name = os.path.splitext(os.path.basename(ds_path))[0]
        print(f"\n=== eval on {ds_name} ({len(rows)}) ===")

        out_path = os.path.join(args.output_dir, f"{ds_name}.jsonl")
        fout = open(out_path, "w", encoding="utf-8")
        pass1 = passk = boxed_n = total = 0
        t0 = time.time()
        for i, r in enumerate(rows):
            problem = r["question"]; gt = str(r["answer"])
            prompt = PROMPT.format(problem=problem)
            if args.apply_chat_template:
                ct_kwargs = {"tokenize": False, "add_generation_prompt": True}
                # Qwen3: enable_thinking=True activates the <think>...</think>
                # block. Other tokenizers ignore unknown kwargs.
                try:
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        enable_thinking=args.enable_thinking,
                        **ct_kwargs,
                    )
                except TypeError:
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": prompt}], **ct_kwargs,
                    )
            inp = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    do_sample=True, temperature=args.temperature, top_p=args.top_p,
                    num_return_sequences=args.num_generations,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.pad_token_id,
                )
            gen = out[:, inp["input_ids"].shape[1]:]
            comps = tok.batch_decode(gen, skip_special_tokens=True)
            corr = [int(is_correct(c, gt)) for c in comps]
            pass1 += corr[0]
            passk += int(any(corr))
            boxed_n += sum(1 for c in comps if extract_boxed(c) is not None)
            total += 1
            fout.write(json.dumps({
                "idx": i, "gt": gt[:200], "rewards": corr,
                "first": comps[0][:600],
            }, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(rows):
                print(f"  [{i+1}/{len(rows)}] pass@1={pass1/total:.3f} pass@{args.num_generations}={passk/total:.3f}  ({time.time()-t0:.0f}s)")
        fout.close()

        summary[ds_name] = {
            "n": total,
            f"pass@1": pass1 / max(1, total),
            f"pass@{args.num_generations}": passk / max(1, total),
            "boxed_rate": boxed_n / max(1, total * args.num_generations),
        }

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
