"""Export a HaFT adapter or historical full state as a standard HF model."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path,
                        help="Training checkpoint directory with adapter_config.json and adapter_model.bin")
    source.add_argument("--state", type=Path,
                        help="Historical full pytorch_model.bin, including frozen weights and HaFT factors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--power", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--tokenizer")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose an empty output directory.")
    if args.adapter and not all((args.adapter / name).is_file()
                                for name in ("adapter_config.json", "adapter_model.bin")):
        parser.error("--adapter must contain adapter_config.json and adapter_model.bin.")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.getenv("HG_AUTH_TOKEN")
    if args.adapter:
        from haft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype="auto", token=token)
        model = PeftModel.from_pretrained(base, str(args.adapter))
        tokenizer_source = args.base_model
        if (args.adapter / "tokenizer_config.json").is_file():
            tokenizer_source = str(args.adapter)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or tokenizer_source, token=token)
    else:
        from training.models import get_haft_models

        model, tokenizer, _ = get_haft_models(
            model_name=args.base_model, r_ab=args.rank, haft=args.power,
            target_modules="q_proj,k_proj,v_proj,o_proj,up_proj,gate_proj,down_proj",
            flashattn=False, haft_normalize=False, haft_normalize_no_dm=False)
        state = torch.load(args.state, map_location="cpu", weights_only=True, mmap=True)
        if not any(key.endswith(".lora_A.default") for key in state):
            raise ValueError("Expected a full historical state dictionary; use --adapter for a training checkpoint.")
        model.load_state_dict(state, strict=True)
        if args.tokenizer:
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, token=token)

    model.eval()
    merged = model.merge_and_unload()
    if args.state:
        if isinstance(merged.lm_head, torch.nn.Sequential):
            merged.lm_head = merged.lm_head[0]
        merged.config.tie_word_embeddings = False
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    print(f"Saved merged HaFT model: {args.output}")


if __name__ == "__main__":
    main()
