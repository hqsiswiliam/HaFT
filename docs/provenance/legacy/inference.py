# python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from datasets import load_dataset, Dataset
import os
from torch.multiprocessing import Pool, set_start_method
from tqdm import tqdm
from typing import List, Dict
import argparse
import json
import multiprocessing as mp
from training.models import get_haft_models, get_fft_models
from haft.utils.config import normalize_haft_fields

COMMON_170K_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.\x20\x20

### Instruction:
{cinput}

### Response:
"""


def setup_model_and_tokenizer(model_path: str, device: str, peft_args: Dict = None):
    if peft_args is None:
        raise ValueError("peft_args must be provided to setup the model and tokenizer.")

    peft_type = peft_args.get('peft_type')
    if peft_type == 'haft':
        print(f'target modules: {peft_args.get("target_modules")}')
        model, tokenizer, model_config = get_haft_models(
            load_bit=16,
            model_name=peft_args['model_name'],
            r_ab=peft_args['r_ab'],
            target_modules=peft_args['target_modules'],
            haft=peft_args['haft'],
            flashattn=True
        )
        # load weights (non-strict to allow missing keys)
        model.load_state_dict(torch.load(os.path.join(model_path, 'pytorch_model.bin')), strict=False)
        # move model to device if necessary
        if torch.cuda.is_available() and device.startswith('cuda'):
            model.to(device)
    elif peft_type == 'fft':
        # device_map must be a mapping or string accepted by transformers; use mapping for single device
        device_map = {"": device} if device != 'cpu' else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=device_map,
            low_cpu_mem_usage=True,
            attn_implementation='flash_attention_2'
        )
        tokenizer = AutoTokenizer.from_pretrained(peft_args['model_name'])
    else:
        raise ValueError(f"Unsupported peft_type: {peft_type}")

    # ensure tokenizer eos/pad tokens exist
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = getattr(tokenizer, "eos_token_id", tokenizer.eos_token_id)

    # special case for qwen
    if 'qwen3' in model_path.lower():
        tokenizer.eos_token = '<|im_end|>'
    return model, tokenizer


def generate_batch(args):
    (
        data_chunk,
        model_name,
        device,
        generation_config,
        gpu_id,
        peft_args,
        # new: allow passing micro_batch_size from outside, default=1 (old behavior)
        # if you don't pass it from parallel_generate, just hardcode here
    ) = args

    micro_batch_size = generation_config.get("micro_batch_size", 1)
    use_common_170k_template = generation_config.get("use_common_170k_template", False)

    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(gpu_id)
        except Exception:
            try:
                torch.cuda.set_device(device)
            except Exception:
                pass

    print(f"Process on GPU {gpu_id} for model {model_name} started.")
    model, tokenizer = setup_model_and_tokenizer(model_name, device, peft_args=peft_args)
    model.eval()
    results = []
    chat_template_kwargs = {}

    if 'qwen3' in model_name.lower():
        chat_template_kwargs['enable_thinking'] = False

    max_input_length = generation_config.get('max_input_length', 512)
    gen_kwargs = dict(
        max_new_tokens=generation_config.get('max_new_tokens', 100),
        temperature=generation_config.get('temperature', 1.0),
        top_p=generation_config.get('top_p', 1.0),
        top_k=generation_config.get('top_k', 50),
        do_sample=generation_config.get('do_sample', True),
        stop_strings=generation_config.get('stop_strings', None),
        tokenizer=tokenizer,
        num_return_sequences=1,
    )

    # model device
    model_device = next(model.parameters()).device if len(list(model.parameters())) > 0 else torch.device(device)

    with torch.no_grad():
        # iterate over data_chunk in steps of micro_batch_size
        for start in tqdm(range(0, len(data_chunk), micro_batch_size), desc=f"Generating on GPU {gpu_id}"):
            batch_items = data_chunk[start:start + micro_batch_size]

            # 1) build batch prompts
            batch_texts = []
            for item in batch_items:
                question = item.get('question') or item.get('instruction')
                if use_common_170k_template:
                    input_text = COMMON_170K_TEMPLATE.format(cinput=question)
                else:
                    messages = [{"role": "user", "content": question}]
                    input_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **chat_template_kwargs
                    )
                batch_texts.append(input_text)

            # 2) tokenize as a batch
            tokenizer.padding_side='left'
            inputs = tokenizer(
                batch_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_input_length
            ).to(model_device)

            # we need input lengths per sample to slice generated outputs later
            input_lengths = (inputs['input_ids'] != tokenizer.pad_token_id).sum(dim=1)

            # 3) generate for the whole batch
            outputs = model.generate(
                **inputs,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **gen_kwargs
            )
            # shape is usually [batch, seq_len]

            # 4) split back per item
            for i, item in enumerate(batch_items):
                # for safety, handle both 2D and 1D (should be 2D)
                if outputs.dim() == 2:
                    output_seq = outputs[i]
                else:
                    # fallback, but unlikely
                    output_seq = outputs

                input_len = int(input_lengths[i].item())
                generated_ids = output_seq[input_len:]

                try:
                    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                except Exception:
                    generated_text = ""

                print(f'generated text: {generated_text}')

                question = item.get('question') or item.get('instruction')
                result = {
                    'question': question,
                    'generated_answer': generated_text
                }
                if 'answer' in item:
                    result['original_answer'] = item['answer']

                # copy other keys
                for key in item:
                    if key not in ['question', 'answer']:
                        result[key] = item[key]

                results.append(result)

    return results


def parallel_generate(
        dataset,
        model_name: str,
        num_processes: int = 4,
        generation_config: Dict = None,
        visible_gpus: List[int] = None,
        peft_args: Dict = None,
):
    if isinstance(dataset, Dataset):
        data_list = [dataset[i] for i in range(len(dataset))]
    else:
        data_list = list(dataset)

    if num_processes <= 0:
        raise ValueError("num_processes must be > 0")

    chunk_size = max(1, len(data_list) // num_processes)
    data_chunks = []
    for i in range(num_processes):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i != num_processes - 1 else len(data_list)
        data_chunks.append(data_list[start_idx:end_idx])

    if torch.cuda.is_available():
        if visible_gpus is None:
            num_gpus = torch.cuda.device_count()
            visible_gpus = list(range(num_gpus))
        devices = [f'cuda:{visible_gpus[i % len(visible_gpus)]}' for i in range(num_processes)]
        print(f"Using devices: {devices}")
    else:
        devices = ['cpu'] * num_processes
        print("CUDA not available, using CPU.")

    args_list = [
        (chunk, model_name, device, generation_config, i, peft_args)
        for i, (chunk, device) in enumerate(zip(data_chunks, devices))
    ]

    print(f"starting parallel processing with {num_processes} processes")
    print(f'Total samples: {len(data_list)}')
    print(f"Samples per process: {[len(chunk) for chunk in data_chunks]}")
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_processes) as pool:
        results_list = pool.map(generate_batch, args_list)
    all_results = []
    for results in results_list:
        all_results.extend(results)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel Text Generation with PEFT Models")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the fine-tuned model')
    # parser.add_argument('--peft_type', type=str, required=True, choices=['haft', 'fft'], help='Type of PEFT model')
    # parser.add_argument('--model_name', type=str, required=True, help='Base model name for tokenizer')
    # parser.add_argument('--r_ab', type=int, default=32, help='Rank for Hira-S model')
    # parser.add_argument('--target_modules', type=str, default='q_proj,v_proj', help='Target modules for LoRA')
    # parser.add_argument('--haft', type=int, default=2)
    parser.add_argument('--num_processes', type=int, default=4, help='Number of parallel processes')
    parser.add_argument('--input_file', type=str, required=True, help='Path to input JSON file')
    parser.add_argument('--output_file', type=str, required=True, help='Path to output JSON file')
    parser.add_argument('--max_samples', type=int, default=-1, help='Maximum number of samples to process')
    parser.add_argument('--gpus', type=str, default=None, help='Comma separated list of GPU ids to use')
    parser.add_argument('--micro_batch', type=int, default=8, help='batch size per gpu')
    parser.add_argument('--use_stopstrings', action='store_true', help='Whether to use predefined stop strings based on dataset')
    args = parser.parse_args()
    try:
        set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    print(f'results will be saved to {args.output_file}')
    visible_gpus = None
    if args.gpus:
        visible_gpus = [int(i) for i in args.gpus.split(',')]
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        print(f'setting CUDA_VISIBLE_DEVICES to {args.gpus}')

    print(f'Loading dataset from {args.input_file}...')
    dataset = load_dataset("json", data_files={'data': args.input_file}, split='data')
    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    generation_config = None
    gen_cfg_path = os.path.join(args.model_path, 'generation_config.json')
    if os.path.exists(gen_cfg_path):
        with open(gen_cfg_path, 'r') as f:
            generation_config = json.load(f)
    print(f'Loaded generation config: {generation_config}')
    output_jsonl = os.path.join('/'.join(args.model_path.split('/')[:-1]), 'output.jsonl')
    if os.path.exists(output_jsonl):
        with open(output_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                peft_config = normalize_haft_fields(json.loads(line))
                break
    else:
        raise ValueError(f'Config file {output_jsonl} does not exist. Please provide model parameters.')
    args.peft_args = {
        'peft_type': peft_config['peft_type'],
        'model_name': peft_config['model_name'],
        'r_ab': peft_config['r_ab'],
        'target_modules': peft_config['target_modules'],
        'haft': peft_config['haft']
    }

    if generation_config is None:
        generation_config = {
            'max_new_tokens': 100,
            'temperature': 1.0,
            'top_p': 1.0,
            'top_k': 50,
            'do_sample': True,
            'max_input_length': 512
        }
    generation_config['micro_batch_size'] = args.micro_batch
    generation_config['use_common_170k_template'] = any(
        key in args.input_file.lower() for key in ['common_170k', 'commonsense_170k']
    )
    STOPSTRINGS = {
        'boolq': ['true', 'false'],
        'piqa': ['solution1', 'solution2'],
        'openbookqa': ['answer1', 'answer2', 'answer3', 'answer4','answer5'],
        'social_i_qa':  ['answer1', 'answer2', 'answer3', 'answer4','answer5'],
        'ARC-Easy':  ['answer1', 'answer2', 'answer3', 'answer4','answer5'],
        'ARC-Challenge':  ['answer1', 'answer2', 'answer3', 'answer4','answer5'],
        'hellaswag': ['ending1', 'ending2', 'ending3', 'ending4'],
        'winogrande': ['option1', 'option2'],
    }
    if args.use_stopstrings:
        for key in STOPSTRINGS.keys():
            if key in args.input_file.lower():
                generation_config['stop_strings'] = STOPSTRINGS[key]
                print(f'Using stop strings for {key}: {generation_config["stop_strings"]}')
    results = parallel_generate(
        dataset,
        model_name=args.model_path,
        num_processes=args.num_processes,
        generation_config=generation_config,
        visible_gpus=visible_gpus,
        peft_args=args.peft_args,
    )

    os.makedirs(os.path.dirname(args.output_file) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    print(f"\nResults saved to {args.output_file}")
    print(f"Processed {len(results)} samples.")
    if results:
        print("Example output:")
        print(json.dumps(results[0], indent=2, ensure_ascii=False))
