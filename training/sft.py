import glob
import os
import pickle
import re
import types, sys

# Do a monkey patch to provide a stub for `prepare_model_for_kbit_training`
def _prepare_model_for_kbit_training_stub(*args, **kwargs):
    raise NotImplementedError(
        "prepare_model_for_kbit_training is not available in your custom peft.\n"
        "Either implement it, install HF peft, or avoid k-bit training paths."
    )

try:
    import peft  # 若没有官方 peft，就造个空模块占位
except ImportError:
    peft = types.ModuleType("peft")
    sys.modules["peft"] = peft

setattr(peft, "prepare_model_for_kbit_training", _prepare_model_for_kbit_training_stub)

import numpy as np
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoTokenizer, EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig

from training.datasets import dataset_map

load_dotenv('.env')
from datetime import datetime
import jsonlines
import torch
import transformers
from pytictoc import TicToc
from training.models import print_trainable_parameters, get_tokenizer, \
    get_fft_models, get_haft_models
import argparse

import os
import torch
import jsonlines
try:
    import deepspeed
except Exception as _ds_error:
    deepspeed = None
    print(f"[warn] DeepSpeed is unavailable: {_ds_error}", file=sys.stderr)
from typing import List, Sequence, Dict, Any
import json


def set_z3_leaf(model):
    from haft.tuners.lora import Linear as HaFTLinear
    deepspeed.utils.set_z3_leaf_modules(model, [HaFTLinear])

parser = argparse.ArgumentParser()
parser.add_argument('--peft_type', choices=['haft', 'fft'], default='haft')
parser.add_argument('--lr_scheduler_type', type=str,
                    choices=['linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant',
                             'constant_with_warmup', 'inverse_sqrt', 'reduce_lr_on_plateau', 'cosine_with_min_lr',
                             'warmup_stable_decay'], default='cosine')
parser.add_argument('--enable_grad_ckpt', action='store_true')
parser.add_argument('--batch', type=int, default=32)
parser.add_argument('--grad_acc', type=int, default=1)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--warmup', type=float, default=10)
parser.add_argument('--weight_decay', type=float, default=0.01)
parser.add_argument('--epoch', type=float, default=1)
parser.add_argument('--lr', type=float, default=1e-5)
parser.add_argument('--model_name', type=str)
parser.add_argument('--ckpt', type=str, default=None)
parser.add_argument('--resume_ckpt', type=str, default=None)
parser.add_argument('--dataset', type=str, default='e2e_nlg',
                    choices=[ 'common_170k', 'sft_inst'])
parser.add_argument('--dataset_analysis', action='store_true')
parser.add_argument('--dataset_ratio', type=float, default=1.0)
parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--ds_config', type=str, default=None)
parser.add_argument('--output_folder', type=str, default='outputs/sft')
parser.add_argument('--load_bit', type=int, default=16)
parser.add_argument('--r_ab', type=int, default=16)
parser.add_argument('--target_modules', type=str, default='q_proj, v_proj')
parser.add_argument('--eval_strategy', type=str, default='epoch', choices=['no', 'steps', 'epoch'])
parser.add_argument('--eval_steps', type=float, default=1.0)
parser.add_argument('--max_length', type=int, default=1024)
parser.add_argument('--seed', default=None, type=int)
parser.add_argument('--do_sample', default='no', type=str)
parser.add_argument('--exp_name', default='', type=str)
parser.add_argument('--save_total_limit', type=int, default=1)
parser.add_argument('--early_stop_patience', type=int, default=0)
parser.add_argument('--print_trainable_only', action='store_true')
parser.add_argument('--flashattn', action='store_true')
parser.add_argument('--haft', type=int, choices=[1, 2, 3, 4], default=2)

COMPUTE_DS_LENGTH = False
args = parser.parse_args()
args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))

# Set the environment variable for wandb
if os.getenv('WANDB_PROJECT') is not None and args.exp_name != '':
    os.environ['WANDB_PROJECT'] = os.getenv('WANDB_PROJECT') + '-' + args.exp_name


dataset_name = args.dataset


args_dict = vars(args)
model_name = args.model_name
peft_type = args.peft_type
# create a directory by time
exp_name = f"{args.output_folder}/{model_name.split('/')[-1]}-{dataset_name}-{peft_type}-lr={format(args.lr, '.2e')}-"
if args.load_bit != 16:
    exp_name = exp_name + f'{args.load_bit}bit-'
if peft_type == 'haft':
    exp_name = exp_name + f'r={args.r_ab}-pow={args.haft}-'
if args.flashattn:
    exp_name += 'flash-'
if args.seed is not None:
    def seed_everything(seed: int):
        import random, os
        import numpy as np
        import torch

        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


    exp_name = exp_name + f'seed={args.seed}-'
    seed_everything(args.seed)
output_dir_by_time = exp_name + args.exp_name + '-' + datetime.now().strftime(
    "%Y-%m-%d-%H-%M-%S")

if args.ds_config is not None:
    if deepspeed is None:
        raise RuntimeError("--ds_config requires a working DeepSpeed installation.")

    torch.cuda.set_device(args.local_rank)
    deepspeed.init_distributed()
    deepspeed.comm.barrier()
    output_dir_by_time = exp_name + args.exp_name + '-' + datetime.now().strftime(
        "%Y-%m-%d-%H-%M")

if args.ckpt is None:
    os.makedirs(output_dir_by_time, exist_ok=True)


class PeftOnlySFTTrainer(SFTTrainer):
    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        model = self.model
        if hasattr(model, "save_pretrained") and self.args.local_rank in (-1, 0):
            model.save_pretrained(output_dir, save_incremental_only=True)
        if self.tokenizer is not None and self.args.local_rank in (-1, 0):
            self.tokenizer.save_pretrained(output_dir)

callbacks = []
report_to = []
try:
    import tensorboard

    print("TensorBoard is supported in the current Python environment.")
    report_to = ['tensorboard']
except ImportError:
    print("TensorBoard is not installed in the current Python environment.")

try:
    if args.ckpt is None and os.getenv('WANDB_KEY') is not None and len(os.getenv('WANDB_KEY')) > 0 and args.local_rank in [-1, 0]:
        import wandb

        wandb.login(key=os.getenv('WANDB_KEY'))
        print("Wandb is supported in the current Python environment.")
        report_to += ['wandb']
except ImportError:
    print("Weights & Biases logging requires the wandb package.")

if args.early_stop_patience > 0:
    callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience))
eval_bz = args.batch

trainer_args = SFTConfig(
    deepspeed=args.ds_config,
    local_rank=args.local_rank,
    overwrite_output_dir=True,
    dataloader_num_workers=args.num_workers,
    resume_from_checkpoint=args.ckpt,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=eval_bz,
    gradient_accumulation_steps=args.grad_acc,
    gradient_checkpointing=args.enable_grad_ckpt,
    lr_scheduler_type=args.lr_scheduler_type,
    warmup_steps=args.warmup if args.warmup >= 1 else 0,
    warmup_ratio=args.warmup if args.warmup < 1 else 0,
    weight_decay=args.weight_decay,
    num_train_epochs=args.epoch,
    learning_rate=args.lr,
    optim='adamw_torch',
    bf16=True if torch.cuda.is_bf16_supported() and args.load_bit == 16 else False,
    fp16=True if not torch.cuda.is_bf16_supported() and args.load_bit == 16 else False,
    metric_for_best_model='eval_loss',
    logging_steps=1,
    remove_unused_columns=False,
    save_on_each_node=False,
    save_only_model=True if args.ckpt is None else False,
    save_safetensors=False,
    output_dir=output_dir_by_time,
    do_eval=True,
    eval_strategy=args.eval_strategy,
    save_strategy=args.eval_strategy,
    save_steps=args.eval_steps,
    logging_strategy='steps',
    save_total_limit=args.save_total_limit,
    report_to=report_to,
    eval_steps=args.eval_steps,  # this means evaluate every 1 epoch
    eval_accumulation_steps=1,
    load_best_model_at_end=False,
    max_length=args.max_length,
    packing=True,
    completion_only_loss=True,
)

# Put model loading later
if peft_type == 'haft':
    model, tokenizer, model_config = get_haft_models(load_bit=args.load_bit,
                                                       model_name=model_name, enable_checkpoint=args.enable_grad_ckpt,
                                                       r_ab=args.r_ab,
                                                       target_modules=args.target_modules,
                                                       haft=args.haft, flashattn=args.flashattn)
    if args.ds_config and 'z3' in args.ds_config:
        set_z3_leaf(model)
elif peft_type == 'fft':
    model, tokenizer, model_config = get_fft_models(load_bit=args.load_bit,
                                                    model_name=model_name, enable_checkpoint=args.enable_grad_ckpt,
                                                    flashattn=args.flashattn)
else:
    raise NotImplementedError('Not supported model!')
trainable_params = []
if peft_type != 'fft':
    trainable_params = print_trainable_parameters(model)

SFT_INST_CHAT_TEMPLATE = """{% set sys_msgs = messages | selectattr('role','equalto','system') | map(attribute='content') | list %}
{% set system_content = (sys_msgs | join('\\n')) if sys_msgs|length > 0 else 'You are a helpful assistant.' %}
{% if bos_token %}{{ bos_token }}{% endif %}
System: {{ system_content }}

{% for message in messages %}{% if message.role == 'user' %}User: {{ message.content | trim }}

{% elif message.role == 'assistant' %}Assistant: {{ message.content | trim }}

{% endif %}{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"""
# 上面这个目前没有用到

COMMON_170K_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.\x20\x20

### Instruction:
{cinput}

### Response:
{target}"""

model.config.pad_token_id = tokenizer.pad_token_id


if tokenizer.pad_token_id is None and 'llama-3' in model_name.lower():
    tokenizer.pad_token = tokenizer.bos_token
    model.config.pad_token_id = tokenizer.bos_token_id
elif tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.unk_token
    model.config.pad_token_id = tokenizer.unk_token_id
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.pad_token_id


# load dataset
data_files = {
    "train": f"{dataset_map[dataset_name]}/train.json",
    "validation": f"{dataset_map[dataset_name]}/validation.json",
    "test": f"{dataset_map[dataset_name]}/test.json",
}
dataset = load_dataset('json', data_files=data_files)
if args.dataset_ratio < 1.0:
    total_size = len(dataset['train'])
    num_samples = int(total_size * args.dataset_ratio)
    dataset['train'] = dataset['train'].shuffle(seed=args.seed).select(range(num_samples))
    print(f'Using {num_samples} samples for training.')
    total_size = len(dataset['validation'])
    num_samples = int(total_size * args.dataset_ratio)
    dataset['validation'] = dataset['validation'].shuffle(seed=args.seed).select(range(num_samples))
    print(f'Using {num_samples} samples for validation.')
train_dataset = dataset['train']
valid_dataset = dataset['validation']
# convert json to message format
def convert_to_message_format(example):
    chat_template_kwargs  = {}
    if 'qwen3' in args.model_name.lower():
        chat_template_kwargs['enable_thinking'] = False
    return {
        "prompt":[{"role": "user", "content": example.get('question') or example.get('instruction')}],
        "completion":[{"role": "assistant", "content": example['output']}],
        "chat_template_kwargs": chat_template_kwargs
    }

def convert_to_standard_format(example):
    return {
        "prompt": example.get('input'),
        "completion": example.get('response'),
    }


def convert_to_common_170k_format(example):
    cinput = example.get('instruction') or example.get('question')
    prompt = COMMON_170K_TEMPLATE.format(cinput=cinput, target='')
    return {
        "prompt": prompt,
        "completion": example['output'],
    }


def convert_to_sft_inst_clean_format(example):
    raw_input = example.get('input', '')
    system_content = "You are a helpful assistant."
    user_content = raw_input

    # 使用正则解析原始字符串
    # 匹配可选的 System 段落，以及必须的 User 段落，一直到 Assistant: 结尾
    match = re.search(r"(?:System:\s*(.*?)\n\n)?User:\s*(.*?)\n\nAssistant:\s*$", raw_input, re.DOTALL)

    if match:
        # 如果匹配到了 System，就替换默认值
        if match.group(1):
            system_content = match.group(1).strip()
        # 提取真正的用户提问内容
        user_content = match.group(2).strip()
    else:
        # 如果正则匹配失败（个别数据格式不一致），作为兜底策略，强行去掉结尾的 Assistant:
        user_content = raw_input.replace("Assistant: ", "").strip()

    # 将提取出的纯净内容构造成标准 messages 列表
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]

    # 使用你代码里定义的 SFT_INST_CHAT_TEMPLATE 进行标准渲染
    # add_generation_prompt=True 会自动在末尾加上干净的 "Assistant: "
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    # 确保 response 也是干净的字符串
    completion = example.get('response', '').strip()
    return {
        "prompt": prompt,
        "completion": completion
    }

# 然后在映射数据集时使用这个新函数
if args.dataset == 'sft_inst':
    train_dataset = train_dataset.map(convert_to_sft_inst_clean_format)
    valid_dataset = valid_dataset.map(convert_to_sft_inst_clean_format)
elif args.dataset == 'common_170k':
    train_dataset = train_dataset.map(convert_to_common_170k_format)
    valid_dataset = valid_dataset.map(convert_to_common_170k_format)
else:
    train_dataset = train_dataset.map(convert_to_message_format)
    valid_dataset = valid_dataset.map(convert_to_message_format)

# initialize trainer
trainer_cls = PeftOnlySFTTrainer if peft_type != 'fft' else SFTTrainer
trainer = trainer_cls(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    callbacks=callbacks,
    args=trainer_args,
    processing_class=tokenizer
)

train_tic = TicToc()
train_tic.tic()
trainer.train()
train_seconds = train_tic.tocvalue()

_output_path = '{}/output.jsonl'.format(output_dir_by_time)
mem_used = torch.cuda.mem_get_info()[1] / 1024 / 1024 - torch.cuda.mem_get_info()[0] / 1024 / 1024

with jsonlines.open(_output_path, mode='w') as writer:
    writer.write(args_dict)
    if peft_type != 'fft':
        writer.write(model_config.to_dict() if model_config.__class__ is not dict else model_config)
    else:
        writer.write('\n')
    writer.write({"mem_used": mem_used, "train_seconds": train_seconds})
    writer.write(trainable_params)
if args.dataset == 'sft_inst' and args.local_rank in [-1, 0]:
    tokenizer.save_pretrained(output_dir_by_time)
if torch.distributed.is_available() and torch.distributed.is_initialized():
    torch.distributed.barrier()
