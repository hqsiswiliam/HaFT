import os

from peft import TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification

import torch
import torch.nn as nn




def get_tokenizer(model_name="facebook/opt-1.3b"):
    model_name = os.environ.get("TOKENIZER_PATH", model_name)
    # Try fast tokenizer first (works for Llama-3.x which ships only
    # tokenizer.json). Fall back to slow if fast is unavailable for older models.
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"), use_fast=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"), use_fast=False,
        )
    if tokenizer is False or tokenizer is None:
        # Some transformers versions return False instead of raising when only
        # one tokenizer flavor is available; retry with the other setting.
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"),
        )
    return tokenizer



def get_fft_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16, flashattn=True, task_type=None,ckpt=None):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    if flashattn:
        load_params['attn_implementation'] = "flash_attention_2"
    if task_type == TaskType.SEQ_CLS:
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"),
            trust_remote_code=True,
            load_in_8bit=(load_bit == 8),
            #         device_map='auto',
            **load_params,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"),
            trust_remote_code=True,
            load_in_8bit=(load_bit == 8),
            #         device_map='auto',
            **load_params,
        )

    tokenizer = get_tokenizer(model_name)
    if ckpt is not None:
        print(f'loading ckpt from {ckpt}') # the ckpt is a safetensor
        model.from_pretrained('./'+ckpt)
    # model.resize_token_embeddings(len(tokenizer.vocab))
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    # print_trainable_parameters(model)
    return model, tokenizer, None


def get_haft_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16,
                      r_ab=16, target_modules=None, init_a='kaiming',
                      init_b='zero', haft=2, flashattn=False,
                      task_type='CAUSAL_LM',
                      haft_normalize=False, haft_normalize_no_dm=False):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    if flashattn:
        load_params['attn_implementation'] = "flash_attention_2"
    if load_bit == 8:
        load_params['load_in_8bit'] = True
    from haft import TaskType
    if task_type == TaskType.SEQ_CLS:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"),
            num_labels=1,
            trust_remote_code=True,
            **load_params,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, token=os.getenv("HG_AUTH_TOKEN"),
            trust_remote_code=True,
            **load_params,
        )
    #     model.resize_token_embeddings(len(tokenizer.vocab))
    tokenizer = get_tokenizer(model_name)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        # NOTE: previously cast 1D params (layernorm) to fp32 for stability.
        # transformers >=4.50 removed the implicit input cast around bf16
        # linears, so a fp32 layernorm output now hits a bf16 q_proj/up_proj
        # and raises "expected mat1 and mat2 to have the same dtype".
        # Keep all params in their loaded dtype (bf16) for compatibility.
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()
    if task_type == 'CAUSAL_LM':
        # In transformers >=4.50 the final RMSNorm runs in fp32 (because we
        # cast 1D params above), so its output is fp32 while lm_head weight is
        # bf16 -> "expected BFloat16 but found Float" inside lm_head. Cast
        # input back to the lm_head weight dtype before the matmul.
        _lm_head_weight = next(model.lm_head.parameters()).dtype
        class CastOutputToFloat(nn.Sequential):
            def forward(self, x):
                if x.dtype != _lm_head_weight:
                    x = x.to(_lm_head_weight)
                return super().forward(x).to(torch.float32)

        model.lm_head = CastOutputToFloat(model.lm_head)
    elif task_type == TaskType.SEQ_CLS:
        _score_weight = next(model.score.parameters()).dtype
        class CastOutputToFloat(nn.Sequential):
            def forward(self, x):
                if x.dtype != _score_weight:
                    x = x.to(_score_weight)
                return super().forward(x).to(torch.float32)

        model.score = CastOutputToFloat(model.score)

    from haft import LoraConfig, get_peft_model
    if target_modules is not None:
        target_modules = target_modules.split(',')
    else:
        target_modules = ["q_proj", "v_proj"]
    if task_type == 'CAUSAL_LM':
        config = LoraConfig(
            scale_ab=1.0,
            r_ab=r_ab,
            lora_alpha=32,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=task_type,
            init_a=init_a,
            init_b=init_b,
            haft=haft,
            haft_normalize=haft_normalize,
            haft_normalize_no_dm=haft_normalize_no_dm,
            modules_to_save=[],
        )
    elif task_type == TaskType.SEQ_CLS:
        config = LoraConfig(
            scale_ab=1.0,
            r_ab=r_ab,
            lora_alpha=32,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=task_type,
            init_a=init_a,
            init_b=init_b,
            haft=haft,
            modules_to_save=["score"],
        )
    else:
        raise NotImplementedError(f'Task type {task_type} is not implemented yet')

    model = get_peft_model(model, config)
    print_trainable_parameters(model)
    return model, tokenizer, config



def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / (all_param+1)}"
    )
    return {"trainable": trainable_params, "all": all_param, "trainable%": 100 * trainable_params / (all_param+1)}
