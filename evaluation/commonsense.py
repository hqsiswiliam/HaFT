"""Greedy generation and first-label accuracy on the eight released splits."""
import argparse
import json
from pathlib import Path

from evaluation.commonsense_protocol import TASKS, TEMPLATE, macro_average, score_task
from preprocessing.common import ROOT, manifest, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="HF-format base, FFT, or merged HaFT model")
    mode.add_argument("--score-dir", type=Path, help="Folder containing TASK.jsonl prediction files")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/commonsense")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    paths = {task: f"data_file/llm_adapt/{TASKS[task][0]}/test.json" for task in args.tasks}
    if not args.score_dir and any(not (ROOT / path).is_file() for path in paths.values()):
        parser.error("Evaluation data are missing. Run python -m preprocessing.prepare_data commonsense.")
    results = {}
    if not args.score_dir:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.truncation_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map)
        model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        if args.score_dir:
            rows = read_rows(args.score_dir / f"{task}.jsonl")
        else:
            data = read_rows(ROOT / paths[task])
            if args.limit:
                data = data[:args.limit]
            rows = []
            with (args.output / f"{task}.jsonl").open("w", encoding="utf-8") as output:
                for example in data:
                    question = example.get("instruction") or example.get("question")
                    prompt = TEMPLATE.format(instruction=question)
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                                       max_length=args.max_input_tokens)
                    inputs = inputs.to(model.get_input_embeddings().weight.device)
                    with torch.inference_mode():
                        sequence = model.generate(
                            **inputs, do_sample=False, num_beams=1,
                            max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
                    answer = tokenizer.decode(sequence[0, inputs.input_ids.shape[1]:],
                                              skip_special_tokens=True)
                    row = {"question": question, "original_answer": example["output"],
                           "generated_answer": answer}
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows.append(row)
        results[task] = score_task(task, rows)
    expected = {entry["materialize_as"]: entry["records"] for entry in manifest()}
    complete = set(results) == set(TASKS) and all(
        results[task]["n"] == expected[paths[task]] for task in results)
    report = {"tasks": results, "scope": "full" if complete else "partial",
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    if set(results) == set(TASKS):
        report["average_accuracy"] = macro_average(results)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
