"""Generate MATH-500 responses or score an existing prediction JSONL."""
import argparse
import json
from pathlib import Path

from evaluation.math_protocol import build_math_prompt, extract_boxed, is_correct, score_rows
from preprocessing.common import ROOT, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="HF-format base, FFT, or merged HaFT model")
    mode.add_argument("--score-file", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data_file/eval/math500.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/math500")
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.score_file:
        rows = read_rows(args.score_file)
        summary = score_rows(rows)
        summary["scope"] = "500-row prediction file" if len(rows) == 500 else "partial"
        print(json.dumps(summary, indent=2))
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.num_generations < 1 or args.temperature <= 0:
        parser.error("Sampling requires --num-generations >= 1 and --temperature > 0.")
    if not args.dataset.is_file():
        parser.error("MATH-500 is missing. See the RLVR setup in docs/DATASETS.md.")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from math_verify import parse  # Fail early if symbolic verification is unavailable.

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map)
    model.eval()
    data = read_rows(args.dataset)
    if args.limit:
        data = data[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    # Preserve the archived evaluator's effective stop-string parsing.
    raw_stops = "\n\nProblem:,\nProblem:,\n\nProblem "
    stops = [s.strip().encode().decode("unicode_escape")
             for s in raw_stops.split(",") if s.strip()]
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for index, example in enumerate(data):
            problem = example.get("question") or example.get("problem")
            gold = str(example["answer"])
            prompt = build_math_prompt(problem, 2)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                    num_return_sequences=args.num_generations, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id, tokenizer=tokenizer, stop_strings=stops)
            completions = tokenizer.batch_decode(
                generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            record = {"idx": index, "problem": problem, "gold": gold,
                      "completions": completions,
                      "preds": [extract_boxed(text) for text in completions]}
            record["corrects"] = [is_correct(gold, pred) for pred in record["preds"]]
            records.append(record)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    summary = score_rows(records)
    summary["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary["scope"] = "full" if len(records) == 500 else "partial"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
