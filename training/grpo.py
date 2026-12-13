import glob
import os
import re
import sys
import types
import json

from training.rewards.math_reward import math_reward


# Do a monkey patch to provide a stub for `prepare_model_for_kbit_training`
def _prepare_model_for_kbit_training_stub(*args, **kwargs):
    raise NotImplementedError(
        "prepare_model_for_kbit_training is not available in your custom peft.\n"
        "Either implement it, install HF peft, or avoid k-bit training paths."
    )

try:
    import peft  # If HF peft is missing, create a stub module.
except ImportError:
    peft = types.ModuleType("peft")
    sys.modules["peft"] = peft

# Stub `llm_blender` (used by trl.judges, but pulls in incompatible old deps
# against transformers>=5). Provide a real-looking ModuleSpec so trl's
# `importlib.util.find_spec("llm_blender")` returns truthy.
import importlib.machinery as _mlib
_stub_lb = types.ModuleType("llm_blender")
_stub_lb.__spec__ = _mlib.ModuleSpec("llm_blender", loader=None)
_stub_lb.__path__ = []  # mark as package so submodule lookups don't traceback
class _LLMBlenderStub:
    def __init__(self, *a, **kw):
        raise RuntimeError("llm_blender stub: not installed in this env.")
_stub_lb.Blender = _LLMBlenderStub
sys.modules["llm_blender"] = _stub_lb


setattr(peft, "prepare_model_for_kbit_training", _prepare_model_for_kbit_training_stub)

# trl 0.19's vllm integration imports vllm_ascend (Huawei NPU-only). Stub it
# out so the import doesn't fail on non-Huawei machines.
if "vllm_ascend" not in sys.modules:
    for _vname in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.device_communicators",
        "vllm_ascend.distributed.device_communicators.pyhccl",
    ):
        _m = types.ModuleType(_vname)
        _m.__spec__ = _mlib.ModuleSpec(_vname, loader=None)
        _m.__path__ = []
        sys.modules[_vname] = _m
    # PyHcclCommunicator is what trl tries to import.
    class _PyHcclStub:
        def __init__(self, *a, **kw):
            raise RuntimeError("vllm_ascend stub: not available on this platform.")
    sys.modules["vllm_ascend.distributed.device_communicators.pyhccl"].PyHcclCommunicator = _PyHcclStub

# vllm registers some configs (aimv2 etc.) that newer transformers already
# bundle natively, causing "already used" errors. Make AutoConfig.register
# idempotent before vllm gets imported.
try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING as _CM
    _orig_register = _CM.register
    def _safe_register(model_type, config, exist_ok=False):
        return _orig_register(model_type, config, exist_ok=True)
    _CM.register = _safe_register
except Exception:
    pass

# Newer transformers (>=4.45) imports PeftMixedModel/PeftModel at top level.
# This repo pins peft==0.3 (legacy) which lacks them; provide stub classes so
# `from peft import PeftMixedModel, PeftModel` doesn't blow up. We never use
# PEFT's adapter machinery at runtime here (HaFT has its own).
class _PeftStub:
    def __init__(self, *a, **kw):
        raise NotImplementedError(
            "Stub PEFT class invoked. This repo's HaFT path does not depend on HF peft; "
            "if you hit this, something tried to actually instantiate a PEFT model."
        )

for _name in ("PeftModel", "PeftMixedModel", "PeftConfig", "PeftType",
              "AutoPeftModel", "AutoPeftModelForCausalLM"):
    if not hasattr(peft, _name):
        setattr(peft, _name, _PeftStub)

import numpy as np
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import EarlyStoppingCallback
from trl import GRPOTrainer, GRPOConfig

load_dotenv(".env")
from datetime import datetime
import jsonlines
import torch
from pytictoc import TicToc
from training.models import (
    print_trainable_parameters,
    get_fft_models,
    get_haft_models,
)
import argparse

try:
    import deepspeed
    _HAS_DEEPSPEED = True
except Exception as _ds_err:
    deepspeed = None
    _HAS_DEEPSPEED = False
    print(f"[warn] deepspeed unavailable ({type(_ds_err).__name__}: {_ds_err}); "
          "single-GPU runs will continue without it.", file=sys.stderr)


def set_z3_leaf(model):
    if not _HAS_DEEPSPEED:
        return
    from haft.tuners.lora import Linear as HaFTLinear

    deepspeed.utils.set_z3_leaf_modules(model, [HaFTLinear])


def _normalize_completion(text):
    text = text or ""
    text = text.replace("<answer>", "").replace("</answer>", "")
    return text.strip()


def _coerce_text(item):
    if isinstance(item, dict):
        for key in ("content", "text", "completion", "response"):
            if key in item:
                return _normalize_completion(item.get(key))
        return _normalize_completion(item.get("value", ""))
    return _normalize_completion(str(item))


def _extract_labels(kwargs, num_completions):
    for key in ("labels", "label", "answers", "ground_truths"):
        if key in kwargs and kwargs[key] is not None:
            labels = kwargs[key]
            break
    else:
        labels = None

    if labels is None and "samples" in kwargs and kwargs["samples"] is not None:
        labels = [s.get("label") or s.get("answer") for s in kwargs["samples"]]

    if labels is None and "batch" in kwargs and kwargs["batch"] is not None:
        batch = kwargs["batch"]
        if isinstance(batch, dict):
            labels = batch.get("label") or batch.get("answer")

    if labels is None:
        raise ValueError(
            "Reward function requires labels. Make sure the dataset includes a `label`/`answer` column "
            "and that GRPOTrainer forwards it to reward functions."
        )

    if isinstance(labels, (str, dict)):
        labels = [labels]

    if len(labels) != num_completions:
        if num_completions % len(labels) == 0:
            repeat = num_completions // len(labels)
            labels = [label for label in labels for _ in range(repeat)]
        else:
            raise ValueError(f"Labels size {len(labels)} does not match completions {num_completions}.")

    return labels


def reward_fn(prompts, completions, **kwargs):
    completions = [_coerce_text(completion) for completion in completions]
    labels = _extract_labels(kwargs, len(completions))
    return [math_reward(completion, label) for completion, label in zip(completions, labels)]


def attach_safe_tokenizer_methods(tokenizer):
    unk_id = getattr(tokenizer, "unk_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        try:
            vocab_size = len(tokenizer)
        except Exception:
            vocab_size = None

    original_decode = tokenizer.decode
    original_batch_decode = tokenizer.batch_decode

    def _sanitize_ids(ids, skip_special_tokens: bool):
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        if not isinstance(ids, (list, tuple)):
            ids = list(ids)

        out = []
        for token_id in ids:
            if isinstance(token_id, (list, tuple)):
                token_id = token_id[0]
            try:
                token_id = int(token_id)
            except Exception:
                token_id = unk_id if unk_id is not None else 0

            if skip_special_tokens and token_id in special_ids:
                continue

            if token_id < 0:
                token_id = pad_id if pad_id is not None else (unk_id if unk_id is not None else 0)
            if vocab_size is not None and token_id >= vocab_size:
                token_id = unk_id if unk_id is not None else 0
            out.append(token_id)
        return out

    def safe_decode(token_ids, skip_special_tokens=True, **kwargs):
        try:
            return original_decode(token_ids, skip_special_tokens=skip_special_tokens, **kwargs)
        except TypeError:
            safe_ids = _sanitize_ids(token_ids, skip_special_tokens=skip_special_tokens)
            tokens = tokenizer.convert_ids_to_tokens(safe_ids, skip_special_tokens=False)
            tokens = [t if isinstance(t, str) else (tokenizer.unk_token or "") for t in tokens]
            try:
                return tokenizer.convert_tokens_to_string(tokens)
            except Exception:
                return "".join(tokens)

    def safe_batch_decode(sequences, skip_special_tokens=True, **kwargs):
        try:
            return original_batch_decode(sequences, skip_special_tokens=skip_special_tokens, **kwargs)
        except TypeError:
            return [safe_decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]

    tokenizer.decode = safe_decode
    tokenizer.batch_decode = safe_batch_decode
    return tokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--peft_type", choices=["haft", "fft"], default="haft")
parser.add_argument(
    "--lr_scheduler_type",
    type=str,
    choices=[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
        "inverse_sqrt",
        "reduce_lr_on_plateau",
        "cosine_with_min_lr",
        "warmup_stable_decay",
    ],
    default="cosine",
)
parser.add_argument("--enable_grad_ckpt", action="store_true")
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--grad_acc", type=int, default=1)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument("--warmup", type=float, default=10)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--epoch", type=float, default=1)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--model_name", "--model", dest="model_name", type=str, required=True)
parser.add_argument("--ckpt", type=str, default=None)
parser.add_argument("--resume_ckpt", type=str, default=None)
parser.add_argument("--dataset_path", type=str, default="data_file/rlvr/rlvr_math_l123_gold50.jsonl")
parser.add_argument("--dataset_ratio", type=float, default=1.0)
parser.add_argument("--eval_ratio", type=float, default=0.0)
parser.add_argument("--local_rank", type=int, default=-1)
parser.add_argument("--ds_config", type=str, default=None)
parser.add_argument("--output_folder", type=str, default="results_grpo")
parser.add_argument("--load_bit", type=int, default=16)
parser.add_argument("--r_ab", type=int, default=16)
parser.add_argument("--target_modules", type=str, default="q_proj, v_proj")
parser.add_argument("--eval_strategy", type=str, default="no", choices=["no", "steps", "epoch"])
parser.add_argument("--eval_steps", type=float, default=1.0)
parser.add_argument("--save_strategy_override", type=str, default=None,
                    choices=[None, "no", "steps", "epoch"],
                    help="If set, overrides save_strategy independent of eval_strategy")
parser.add_argument("--save_steps_override", type=int, default=None,
                    help="If set with --save_strategy_override=steps, save every N steps")
parser.add_argument("--max_grad_norm", type=float, default=1.0,
                    help="Max gradient norm for clipping (HF default 1.0; lower=more conservative)")
parser.add_argument("--skip_grad_threshold", type=float, default=0.0,
                    help="If > 0, skip optimizer step (zero grads) when raw grad norm > this. "
                    "Use ~10-20 to drop spike steps that destabilize FFT RLVR. Default 0=disabled.")
parser.add_argument("--max_prompt_length", type=int, default=1024)
parser.add_argument("--max_completion_length", type=int, default=256)
parser.add_argument("--num_generations", type=int, default=4)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--top_p", type=float, default=1.0)
parser.add_argument("--beta", type=float, default=None,
                    help="Explicit KL coefficient; omitted preserves the installed TRL default.")
parser.add_argument("--use_vllm", action="store_true")
parser.add_argument("--seed", default=None, type=int)
parser.add_argument("--exp_name", default="", type=str)
parser.add_argument("--save_total_limit", type=int, default=1)
parser.add_argument("--early_stop_patience", type=int, default=0)
parser.add_argument("--print_trainable_only", action="store_true")
parser.add_argument("--flashattn", action="store_true")
parser.add_argument("--haft", type=int, choices=[1, 2, 3, 4], default=2)
parser.add_argument("--apply_chat_template", action="store_true", default=False)
parser.add_argument("--enable_thinking", action="store_true", default=False)

args = parser.parse_args()
args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))

# NOTE: HaFT + vLLM rollout uses Method B: trl's _move_model_to_vllm() calls
# model.merge_adapter() before shipping weights, which folds W^s*(A@B) into the
# base weight. After sync, unmerge_adapter() restores. Our haft/tuners/lora.py
# Linear.merge()/unmerge() now correctly stash and apply the W^s-scaled delta,
# so vLLM samples from the exact same effective W'=W+W^s*(A@B) the trainer uses.

# Set the environment variable for wandb
if os.getenv("WANDB_PROJECT") is not None and args.exp_name != "":
    os.environ["WANDB_PROJECT"] = os.getenv("WANDB_PROJECT") + "-" + args.exp_name

model_name = args.model_name
peft_type = args.peft_type

exp_name = f"{args.output_folder}/{model_name.split('/')[-1]}-rlvr-{peft_type}-lr={format(args.lr, '.2e')}-"
if args.load_bit != 16:
    exp_name = exp_name + f"{args.load_bit}bit-"
if peft_type == "haft":
    exp_name = exp_name + f"r={args.r_ab}-pow={args.haft}-"
if args.flashattn:
    exp_name += "flash-"
if args.seed is not None:
    def seed_everything(seed: int):
        import random
        import numpy as np
        import torch

        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

    exp_name = exp_name + f"seed={args.seed}-"
    seed_everything(args.seed)

output_dir_by_time = exp_name + args.exp_name + "-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

if args.ds_config is not None:
    if not _HAS_DEEPSPEED:
        raise RuntimeError("--ds_config given but deepspeed failed to import; "
                           "fix the deepspeed install or run single-GPU without --ds_config.")
    torch.cuda.set_device(args.local_rank)
    deepspeed.init_distributed()
    deepspeed.comm.barrier()
    output_dir_by_time = exp_name + args.exp_name + "-" + datetime.now().strftime("%Y-%m-%d-%H-%M")

if args.ckpt is None:
    os.makedirs(output_dir_by_time, exist_ok=True)


class PeftOnlyGRPOTrainer(GRPOTrainer):
    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        model = self.model
        if hasattr(model, "save_pretrained") and self.args.local_rank in (-1, 0):
            model.save_pretrained(output_dir, save_incremental_only=True)
        if self.tokenizer is not None and self.args.local_rank in (-1, 0):
            self.tokenizer.save_pretrained(output_dir)

    def _move_model_to_vllm(self):
        """Override trl's vLLM weight sync for HaFT.

        trl gates the merge/unmerge dance behind ``is_peft_model(model)``,
        which uses ``isinstance(model, peft.PeftModel)``. Our HaFT models
        are instances of ``haft.PeftModel`` (a different class hierarchy
        from HF peft), so the trl check returns False and the trainer would
        ship the un-folded base weights to vLLM — meaning vLLM samples from
        plain ``W`` while training updates ``W + W^s*(A@B)``.

        Method B: explicitly call ``merge_adapter()`` (which folds the
        HaFT delta into ``self.weight``) before pushing weights, then
        ``unmerge_adapter()`` to restore. After our lora.py fixes both ops
        are exact inverses.
        """
        from contextlib import nullcontext
        # Under ZeRO-3 base params are sharded across ranks; we must gather
        # them before merging the adapter and shipping to vLLM.
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed
            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        is_haft = (
            hasattr(self.model, "merge_adapter")
            and hasattr(self.model, "unmerge_adapter")
            and not _accel_is_peft_model(self.model)
        )

        if not is_haft:
            return super()._move_model_to_vllm()

        # Under ZeRO-3: hold ONE outer GatheredParameters context that
        # covers merge_adapter -> ship -> unmerge_adapter. Rationale:
        #   - The previous implementation issued 3 separate gather/re-shard
        #     cycles (merge inner-gather, per-param gather, unmerge inner-gather).
        #     Each re-shard was a candidate window for the
        #     "CheckpointError: shape [d] vs [0]" bug seen under
        #     ZeRO-3 + gradient_checkpointing.
        #   - Nested GatheredParameters inside merge/unmerge become a no-op
        #     because the params are already in the gathered state.
        #   - modifier_rank=0 makes the in-place add_ semantics unambiguous
        #     across DeepSpeed versions: rank 0 mutates, DeepSpeed broadcasts
        #     the update on context exit before re-partitioning.
        if zero_stage_3:
            all_params = [p for n, p in self.model.named_parameters() if "lora_" not in n]
            with gather_if_zero3(all_params, modifier_rank=0):
                self.model.merge_adapter()
                try:
                    for name, param in self.model.named_parameters():
                        if "lora_" in name:
                            continue
                        clean = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if "modules_to_save" in clean or "original_module" in clean:
                            continue
                        # Skip lm_head: HaFT never targets it (target_modules
                        # is q/k/v/o/up/gate/down_proj), so base weight is
                        # unchanged. vLLM already loaded the correct lm_head at
                        # init. Non-tied models (e.g. Llama-3.1-8B) name lm_head
                        # as `lm_head.0.weight` on the vLLM side and this
                        # mismatch triggers a load_weights ValueError.
                        if clean == "lm_head.weight" or clean.startswith("lm_head."):
                            continue
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(clean, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(clean, param.data)])
                finally:
                    self.model.unmerge_adapter()
        else:
            self.model.merge_adapter()
            try:
                for name, param in self.model.named_parameters():
                    if "lora_" in name:
                        continue
                    clean = name.removeprefix("base_model.model.").replace(".base_layer", "")
                    if "modules_to_save" in clean or "original_module" in clean:
                        continue
                    # Skip lm_head: HaFT never targets it (target_modules
                    # is q/k/v/o/up/gate/down_proj), so base weight is
                    # unchanged. vLLM already loaded the correct lm_head at
                    # init. Non-tied models (e.g. Llama-3.1-8B) name lm_head
                    # as `lm_head.0.weight` on the vLLM side and this
                    # mismatch triggers a load_weights ValueError.
                    if clean == "lm_head.weight" or clean.startswith("lm_head."):
                        continue
                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(clean, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                        llm_model.load_weights([(clean, param.data)])
            finally:
                self.model.unmerge_adapter()

        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()


# Cache the accelerate is_peft_model so the override above doesn't re-import on every step.
from accelerate.utils import is_peft_model as _accel_is_peft_model


callbacks = []
report_to = []
try:
    import tensorboard

    print("TensorBoard is supported in the current Python environment.")
    report_to = ["tensorboard"]
except ImportError:
    print("TensorBoard is not installed in the current Python environment.")

try:
    if (
        args.ckpt is None
        and os.getenv("WANDB_KEY") is not None
        and len(os.getenv("WANDB_KEY")) > 0
        and args.local_rank in [-1, 0]
    ):
        import wandb

        wandb.login(key=os.getenv("WANDB_KEY"))
        print("Wandb is supported in the current Python environment.")
        report_to += ["wandb"]
except ImportError:
    print("Wandb is not installed in the current Python environment.")

if args.early_stop_patience > 0:
    callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience))

_grpo_init_kwargs = dict(
    deepspeed=args.ds_config,
    local_rank=args.local_rank,
    overwrite_output_dir=True,
    dataloader_num_workers=args.num_workers,
    resume_from_checkpoint=args.ckpt,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_acc,
    gradient_checkpointing=args.enable_grad_ckpt,
    # use_reentrant=False is required for DDP/ZeRO + HaFT, otherwise lora_B
    # gets "marked as ready twice" because the reentrant autograd path reuses
    # the same param across multiple backward passes.
    gradient_checkpointing_kwargs={"use_reentrant": False} if args.enable_grad_ckpt else None,
    lr_scheduler_type=args.lr_scheduler_type,
    warmup_steps=args.warmup if args.warmup >= 1 else 0,
    warmup_ratio=args.warmup if args.warmup < 1 else 0,
    weight_decay=args.weight_decay,
    num_train_epochs=args.epoch,
    learning_rate=args.lr,
    optim="adamw_torch",
    bf16=True if torch.cuda.is_bf16_supported() and args.load_bit == 16 else False,
    fp16=True if not torch.cuda.is_bf16_supported() and args.load_bit == 16 else False,
    logging_steps=1,
    remove_unused_columns=False,
    save_on_each_node=False,
    save_only_model=True if args.ckpt is None else False,
    save_safetensors=False,
    output_dir=output_dir_by_time,
    eval_strategy=args.eval_strategy,
    save_strategy=(args.save_strategy_override if args.save_strategy_override else args.eval_strategy),
    save_steps=(args.save_steps_override if args.save_steps_override else args.eval_steps),
    max_grad_norm=args.max_grad_norm,
    logging_strategy="steps",
    save_total_limit=args.save_total_limit,
    report_to=report_to,
    eval_steps=args.eval_steps,
    eval_accumulation_steps=1,
    load_best_model_at_end=False,
)

import inspect
_grpo_init_params = inspect.signature(GRPOConfig.__init__).parameters

def _maybe_add(name, value):
    if name in _grpo_init_params:
        _grpo_init_kwargs[name] = value

_maybe_add("max_prompt_length", args.max_prompt_length)
_maybe_add("max_completion_length", args.max_completion_length)
_maybe_add("num_generations", args.num_generations)
_maybe_add("temperature", args.temperature)
_maybe_add("top_p", args.top_p)
if args.beta is not None:
    if "beta" not in _grpo_init_params:
        raise RuntimeError("The installed GRPOConfig does not accept an explicit KL coefficient.")
    _grpo_init_kwargs["beta"] = args.beta
if args.use_vllm:
    _maybe_add("use_vllm", True)
    _maybe_add("vllm_enable_sleep_mode", True)
    _maybe_add("vllm_mode", os.getenv("VLLM_MODE", "colocate"))
    _maybe_add("vllm_gpu_memory_utilization", float(os.getenv("VLLM_GPU_MEM", "0.3")))
    _maybe_add("vllm_tensor_parallel_size", int(os.getenv("VLLM_TP", "1")))

# Drop unsupported kwargs across trl/transformers versions (e.g. trl 0.24 dropped
# `overwrite_output_dir`). Keep only kwargs the current GRPOConfig accepts.
_dropped = [k for k in list(_grpo_init_kwargs) if k not in _grpo_init_params]
for _k in _dropped:
    _grpo_init_kwargs.pop(_k)
if _dropped:
    print(f"[info] dropping GRPOConfig kwargs not supported by installed trl: {_dropped}")

trainer_args = GRPOConfig(**_grpo_init_kwargs)


def _set_if(obj, name, value):
    if hasattr(obj, name):
        setattr(obj, name, value)


if peft_type == "haft":
    model, tokenizer, model_config = get_haft_models(
        load_bit=args.load_bit,
        model_name=model_name,
        enable_checkpoint=args.enable_grad_ckpt,
        r_ab=args.r_ab,
        target_modules=args.target_modules,
        haft=args.haft,
        flashattn=args.flashattn,
    )
    if args.ds_config and "z3" in args.ds_config:
        set_z3_leaf(model)
elif peft_type == "fft":
    model, tokenizer, model_config = get_fft_models(
        load_bit=args.load_bit,
        model_name=model_name,
        enable_checkpoint=args.enable_grad_ckpt,
        flashattn=args.flashattn,
    )
else:
    raise NotImplementedError("Not supported model!")

trainable_params = []
if peft_type != "fft":
    trainable_params = print_trainable_parameters(model)

model.config.pad_token_id = tokenizer.pad_token_id
if tokenizer.pad_token_id is None and "llama-3" in model_name.lower():
    tokenizer.pad_token = tokenizer.bos_token
    model.config.pad_token_id = tokenizer.bos_token_id
elif tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.unk_token
    model.config.pad_token_id = tokenizer.unk_token_id
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.pad_token_id

if getattr(model, "generation_config", None) is not None:
    if getattr(model.generation_config, "pad_token_id", None) is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.generation_config, "eos_token_id", None) is None:
        model.generation_config.eos_token_id = tokenizer.eos_token_id

# Llama-3 Instruct: chat template ends with <|eot_id|> (128009), but the
# tokenizer's `eos_token_id` defaults to <|end_of_text|> (128001) which is
# rarely emitted by the model after instruction tuning. Override the
# tokenizer's eos_token_id so generation actually stops.
def _maybe_fix_llama3_eos(tok, mdl_name):
    eot_id = tok.convert_tokens_to_ids("<|eot_id|>") if tok else None
    # Skip if the tokenizer doesn't have <|eot_id|> at all (non-Llama-3).
    if eot_id is None or eot_id == getattr(tok, "unk_token_id", -1) or eot_id < 0:
        return
    if getattr(tok, "eos_token_id", None) != eot_id:
        print(f"[fix] Overriding tokenizer eos_token_id "
              f"{tok.eos_token_id} -> {eot_id} (<|eot_id|>) for Llama-3 chat compatibility")
        tok.eos_token = "<|eot_id|>"
    if getattr(model, "generation_config", None) is not None:
        # Keep both <|end_of_text|> and <|eot_id|> as stop tokens.
        eos_list = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(eos_list, int):
            eos_list = [eos_list]
        eos_list = list(eos_list or [])
        if eot_id not in eos_list:
            eos_list.append(eot_id)
        model.generation_config.eos_token_id = eos_list

_maybe_fix_llama3_eos(tokenizer, model_name)




import warnings


def _extract_prompt(example):
    if "prompt" in example and example["prompt"] is not None:
        return example["prompt"]
    if "question" in example and example["question"] is not None:
        return example["question"]
    if "instruction" in example and example["instruction"] is not None:
        return example["instruction"]
    raise KeyError("example does not contain a prompt/question/instruction field")


_CHAT_TEMPLATE_OVERHEAD = None


def _estimate_chat_template_overhead():
    """Approximate # of tokens that the chat template adds around the user content."""
    global _CHAT_TEMPLATE_OVERHEAD
    if _CHAT_TEMPLATE_OVERHEAD is not None:
        return _CHAT_TEMPLATE_OVERHEAD
    try:
        wrapped = tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
        _CHAT_TEMPLATE_OVERHEAD = len(tokenizer.encode(wrapped, add_special_tokens=False))
    except Exception:
        _CHAT_TEMPLATE_OVERHEAD = 16  # conservative fallback
    return _CHAT_TEMPLATE_OVERHEAD


_MATH_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put the final answer inside \\boxed{{}}.\n\n"
    "Problem: {problem}"
)


def to_prompt_only(example):
    raw_prompt = _extract_prompt(example)
    if "conversations" not in example:
        raw_prompt = _MATH_PROMPT_TEMPLATE.format(problem=raw_prompt)

    # If conversations: pre-stringify with chat template (cannot easily truncate inside structured messages)
    if args.apply_chat_template and "conversations" in example:
        messages = raw_prompt[:-1]
        warnings.warn("prompt has been truncated to the last message")
        original_thinking = getattr(tokenizer, "enable_thinking", None)
        if hasattr(tokenizer, "enable_thinking"):
            tokenizer.enable_thinking = args.enable_thinking
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
        except Exception as e:
            print(f"Warning: Failed to apply chat template: {e}; using raw concatenation")
            prompt = "\n".join(m.get("content", "") for m in messages)
        if original_thinking is not None:
            tokenizer.enable_thinking = original_thinking
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_tokens) > args.max_prompt_length:
            original_len = len(prompt_tokens)
            prompt_tokens = prompt_tokens[-args.max_prompt_length:]
            prompt = tokenizer.decode(prompt_tokens, skip_special_tokens=False)
            if not hasattr(to_prompt_only, "_truncation_warned"):
                print(f"\n⚠️  Some `conversations` prompts exceed max_prompt_length ({args.max_prompt_length}); "
                      f"keeping last {args.max_prompt_length} tokens (e.g. {original_len} -> {args.max_prompt_length}).\n")
                to_prompt_only._truncation_warned = True
        return {"prompt": prompt, "label": example.get("answer")}

    if not args.apply_chat_template and "conversations" in example:
        raise NotImplementedError("Conversations not supported without apply_chat_template")

    # Plain string prompt path: truncate the RAW user text first, then apply chat template.
    user_text = raw_prompt
    user_tokens = tokenizer.encode(user_text, add_special_tokens=False)

    if args.apply_chat_template:
        budget = args.max_prompt_length - _estimate_chat_template_overhead()
    else:
        budget = args.max_prompt_length

    if budget <= 0:
        budget = max(1, args.max_prompt_length // 2)

    if len(user_tokens) > budget:
        original_len = len(user_tokens)
        # Keep the tail of the user text.
        user_tokens = user_tokens[-budget:]
        user_text = tokenizer.decode(user_tokens, skip_special_tokens=False)
        if not hasattr(to_prompt_only, "_truncation_warned"):
            print(f"\n⚠️  Some prompts exceed effective budget ({budget} tokens, "
                  f"max_prompt_length={args.max_prompt_length}); truncating raw user text BEFORE chat template.")
            print(f"   First example: {original_len} -> {len(user_tokens)} user tokens.\n")
            to_prompt_only._truncation_warned = True

    if args.apply_chat_template:
        messages = [{"role": "user", "content": user_text}]
        original_thinking = getattr(tokenizer, "enable_thinking", None)
        if hasattr(tokenizer, "enable_thinking"):
            tokenizer.enable_thinking = args.enable_thinking
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
        except Exception as e:
            print(f"Warning: Failed to apply chat template: {e}; using raw user text instead")
            prompt = user_text
        if original_thinking is not None:
            tokenizer.enable_thinking = original_thinking
    else:
        prompt = user_text

    return {"prompt": prompt, "label": example.get("answer")}


# 保留原函数名的别名, 保持向后兼容
convert_to_prompt_format = to_prompt_only


data_files = {"train": args.dataset_path}
dataset = load_dataset("json", data_files=data_files)

if args.eval_ratio and args.eval_ratio > 0:
    split = dataset["train"].train_test_split(test_size=args.eval_ratio, seed=args.seed)
    train_dataset = split["train"]
    valid_dataset = split["test"]
else:
    train_dataset = dataset["train"]
    valid_dataset = None

if args.dataset_ratio < 1.0:
    total_size = len(train_dataset)
    num_samples = int(total_size * args.dataset_ratio)
    train_dataset = train_dataset.shuffle(seed=args.seed).select(range(num_samples))
    if valid_dataset is not None:
        total_size = len(valid_dataset)
        num_samples = int(total_size * args.dataset_ratio)
        valid_dataset = valid_dataset.shuffle(seed=args.seed).select(range(num_samples))

train_dataset = train_dataset.map(convert_to_prompt_format)
if valid_dataset is not None:
    valid_dataset = valid_dataset.map(convert_to_prompt_format)

processing = attach_safe_tokenizer_methods(tokenizer)

# trl >=0.20 sets `model.warnings_issued["estimate_tokens"] = True` on init,
# which goes through __getattr__ on the HaFT PEFT wrapper and bottoms out at
# the base PreTrainedModel. Newer transformers versions removed `warnings_issued`
# as an instance attribute on PreTrainedModel, so add it explicitly.
def _ensure_warnings_issued(m):
    if not hasattr(m, "warnings_issued") or not isinstance(getattr(m, "warnings_issued", None), dict):
        try:
            object.__setattr__(m, "warnings_issued", {})
        except Exception:
            try:
                setattr(m, "warnings_issued", {})
            except Exception:
                pass

_ensure_warnings_issued(model)
if hasattr(model, "base_model"):
    _ensure_warnings_issued(model.base_model)
    if hasattr(model.base_model, "model"):
        _ensure_warnings_issued(model.base_model.model)

trainer_cls = PeftOnlyGRPOTrainer if peft_type != "fft" else GRPOTrainer
trainer_kwargs = {
    "model": model,
    "train_dataset": train_dataset,
    "eval_dataset": valid_dataset,
    "callbacks": callbacks,
    "args": trainer_args,
    "reward_funcs": [reward_fn],
}

import inspect

init_params = inspect.signature(trainer_cls.__init__).parameters
if "processing_class" in init_params:
    trainer_kwargs["processing_class"] = processing
elif "tokenizer" in init_params:
    trainer_kwargs["tokenizer"] = processing

trainer = trainer_cls(**trainer_kwargs)


# Optional: skip optimizer step on grad spike (RLVR FFT stability fix).
# This monkey-patches accelerator.clip_grad_norm_ so that when the raw
# grad norm exceeds --skip_grad_threshold, we zero all grads instead of
# clipping. The optimizer.step() then becomes a no-op.
if args.skip_grad_threshold > 0:
    _orig_clip = trainer.accelerator.clip_grad_norm_
    _skip_thr = float(args.skip_grad_threshold)
    _skip_count = [0]

    def _clip_with_skip(parameters, max_norm, norm_type=2.0):
        norm = _orig_clip(parameters, max_norm, norm_type=norm_type)
        try:
            norm_val = float(norm)
        except Exception:
            norm_val = float(getattr(norm, "item", lambda: 0.0)())
        if norm_val > _skip_thr:
            _skip_count[0] += 1
            print(f"[skip_grad] step grad_norm={norm_val:.2f} > {_skip_thr}, "
                  f"zeroing grads (skipped={_skip_count[0]})", flush=True)
            for p in parameters:
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()
        return norm

    trainer.accelerator.clip_grad_norm_ = _clip_with_skip
    print(f"[skip_grad] enabled with threshold={_skip_thr}", flush=True)


# Install SIGTERM/SIGINT handler so SLURM `scancel` (which sends SIGTERM
# first, then SIGKILL after grace period) gives us a chance to save the
# adapter. Without this, cancelling mid-training loses everything.
import signal as _signal
_save_dir = output_dir_by_time

def _save_on_signal(signum, frame):
    print(f"\n[signal] received signum={signum}, attempting trainer.save_model...", flush=True)
    try:
        trainer.save_model(_save_dir)
        print(f"[signal] saved to {_save_dir}", flush=True)
    except Exception as e:
        print(f"[signal] save failed: {e}", flush=True)
    # Re-raise as SystemExit so trainer cleanly stops
    raise SystemExit(0)

try:
    _signal.signal(_signal.SIGTERM, _save_on_signal)
    _signal.signal(_signal.SIGINT, _save_on_signal)
    print("[signal] SIGTERM/SIGINT handlers installed for graceful save", flush=True)
except Exception as _sigexc:
    print(f"[signal] could not install handlers: {_sigexc}", flush=True)

train_tic = TicToc()
train_tic.tic()
trainer.train()
train_seconds = train_tic.tocvalue()

# Always save the final adapter/model (we set save_strategy=no during
# training to skip mid-run checkpoints, so without this we'd lose the
# final state).
trainer.save_model(output_dir_by_time)
print(f"[save] final model saved to {output_dir_by_time}")

_output_path = "{}/output.jsonl".format(output_dir_by_time)
mem_used = torch.cuda.mem_get_info()[1] / 1024 / 1024 - torch.cuda.mem_get_info()[0] / 1024 / 1024

with jsonlines.open(_output_path, mode="w") as writer:
    writer.write(vars(args))
    if peft_type != "fft":
        writer.write(model_config.to_dict() if model_config.__class__ is not dict else model_config)
    else:
        writer.write("\n")
    writer.write({"mem_used": mem_used, "train_seconds": train_seconds})
    writer.write(trainable_params)

if args.local_rank >= 0 and _HAS_DEEPSPEED:
    deepspeed.comm.barrier()
