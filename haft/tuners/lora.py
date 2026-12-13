# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
# Modified by the HaFT authors to implement and export HaFT weight updates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
import re
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ..utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    ModulesToSaveWrapper,
    PeftConfig,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
)

@dataclass
class LoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`LoraModel`].

    Args:
        r (`int`): Lora attention dimension.
        target_modules (`Union[List[str],str]`): The names of the modules to apply Lora to.
        lora_alpha (`float`): The alpha parameter for Lora scaling.
        lora_dropout (`float`): The dropout probability for Lora layers.
        fan_in_fan_out (`bool`): Set this to True if the layer to replace stores weight like (fan_in, fan_out).
        For example, gpt-2 uses `Conv1D` which stores weights like (fan_in, fan_out) and hence this should be set to `True`.:
        bias (`str`): Bias type for Lora. Can be 'none', 'all' or 'lora_only'
        modules_to_save (`List[str]`):List of modules apart from LoRA layers to be set as trainable
            and saved in the final checkpoint.
    """
    init_a: str = field(default='kaiming')
    init_b: str = field(default='zero')
    haft:int = field(default=0)
    haft_normalize: bool = field(default=False, metadata={
        "help": "If True, normalize W^k by its Frobenius norm and rescale by "
        "sqrt(d*m) so the (A@B) modulator sees an O(1)-magnitude gate. Fixes "
        "vanishing gradients when W entries are small (typical for large k)."
    })
    haft_normalize_no_dm: bool = field(default=False, metadata={
        "help": "Variant of haft_normalize: divide W^k by its Frobenius norm "
        "but skip the sqrt(d*m) rescale. Gives ||W_k||_F = 1 (unit Frobenius) "
        "instead of sqrt(d*m). Mutually exclusive with haft_normalize; if both "
        "are set, haft_normalize_no_dm wins."
    })
    r_ab: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with Lora."
                    "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    lora_alpha: int = field(default=None, metadata={"help": "Lora alpha"})
    lora_dropout: float = field(default=0, metadata={"help": "Lora dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for Lora. Can be 'none', 'all' or 'lora_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
                    "For example, in Sequence Classification or Token Classification tasks, "
                    "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    init_lora_weights: bool = field(
        default=True,
        metadata={"help": "Whether to initialize the weights of the Lora layers."},
    )

    scale_ab: float = field(
        default=1.0,
        metadata={"help": "The scale factor to scaling the product of A and B"}
    )
    train_a: bool = field(default=True,
                          metadata={"help": "train HaFT A"},
                          )
    train_b: bool = field(default=True,
                          metadata={"help": "train HaFT B"},
                          )
    def __post_init__(self):
        self.peft_type = PeftType.LORA


class LoraModel(torch.nn.Module):

    def __init__(self, model, config, adapter_name):
        super().__init__()
        self.model = model
        # self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_lora_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError(
                "LoraModel supports only 1 adapter with bias. When using multiple adapters, set bias to 'none' for all adapters."
            )
        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias, config)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)

    def _find_and_replace(self, adapter_name):
        lora_config: LoraConfig = self.peft_config[adapter_name]
        if getattr(self.model, "is_loaded_in_8bit", False):
            raise ValueError("HaFT requires unquantized weights.")
        is_target_modules_in_base_model = False
        kwargs = {
            "r_ab": lora_config.r_ab,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "init_a": lora_config.init_a,
            "init_b": lora_config.init_b,
            "haft": lora_config.haft,
            "haft_normalize": lora_config.haft_normalize,
            "haft_normalize_no_dm": lora_config.haft_normalize_no_dm,
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(lora_config.target_modules, str):
                target_module_found = re.fullmatch(lora_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in lora_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = _get_submodules(self.model, key)
                if isinstance(target, LoraLayer):
                    if (target.haft, target.haft_normalize, target.haft_normalize_no_dm) != (
                        lora_config.haft, lora_config.haft_normalize, lora_config.haft_normalize_no_dm
                    ):
                        raise ValueError("Adapters on the same layer must use the same HaFT power and normalization.")
                    target.update_layer(adapter_name, lora_config.r_ab, lora_config.init_a,
                                        lora_config.init_b, lora_config.init_lora_weights)
                    continue
                if isinstance(target, torch.nn.Linear):
                    in_features, out_features = target.in_features, target.out_features
                    if kwargs["fan_in_fan_out"]:
                        warnings.warn("Setting fan_in_fan_out=False for torch.nn.Linear.")
                        kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
                elif isinstance(target, Conv1D):
                    in_features, out_features = getattr(target.weight, "ds_shape", target.weight.shape)
                    if not kwargs["fan_in_fan_out"]:
                        warnings.warn("Setting fan_in_fan_out=True for Conv1D.")
                        kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
                else:
                    raise ValueError(f"HaFT does not support target module {type(target).__name__}.")
                new_module = Linear(adapter_name, in_features, out_features, bias=target.bias is not None, **kwargs)
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {lora_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if hasattr(old_module, "bias"):
            if old_module.bias is not None:
                new_module.bias = old_module.bias

        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

        # dispatch to correct device
        for name, module in new_module.named_modules():
            if "lora_" in name:
                module.to(old_module.weight.device)

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

    def get_peft_config_as_dict(self, inference: bool = False):
        config_dict = {}
        for key, value in self.peft_config.items():
            config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(value).items()}
            if inference:
                config["inference_mode"] = True
        config_dict[key] = config
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)

    def set_adapter(self, adapter_name):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                if module.merged:
                    warnings.warn("Adapter cannot be set when the model is merged. Unmerging the model first.")
                    module.unmerge()
                module.active_adapter = adapter_name

    def merge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.merge()

    def unmerge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.unmerge()

    @staticmethod
    def _prepare_lora_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[model_config["model_type"]]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def merge_and_unload(self):
        if getattr(self.config, "model_type", None) == "gpt2":
            raise ValueError("GPT2 models are not supported for merging LORA layers")

        if getattr(self.model, "is_loaded_in_8bit", False):
            raise ValueError("Cannot merge LORA layers when the model is loaded in 8-bit mode")

        key_list = [key for key, _ in self.model.named_modules() if "lora" not in key]
        for key in key_list:
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
            if isinstance(target, LoraLayer):
                bias = target.bias is not None
                new_module = torch.nn.Linear(target.in_features, target.out_features, bias=bias)
                target.merge()
                self._replace_module(parent, target_name, new_module, target)

            # save any additional trainable modules part of `modules_to_save`
            if isinstance(target, ModulesToSaveWrapper):
                setattr(parent, target_name, target.modules_to_save[target.active_adapter])

        return self.model

# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with PyTorch FSDP


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License. See LICENSES/MIT-LoRA.txt.
#  ------------------------------------------------------------------------------------------


# had to adapt it for `lora_only` to work
def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none", config: LoraConfig = None) -> None:
    for name, parameter in model.named_parameters():
        if "lora_A." in name:
            parameter.requires_grad = config is None or config.train_a
        elif "lora_B." in name:
            parameter.requires_grad = config is None or config.train_b
        else:
            parameter.requires_grad = False
    if bias == "none":
        pass
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError


class LoraLayer:
    def __init__(self, in_features: int, out_features: int):
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.merged = False
        self.disable_adapters = False
        self.in_features = in_features
        self.out_features = out_features

    def update_layer(self, adapter_name, r_ab, init_a, init_b, init_lora_weights):
        if r_ab <= 0:
            raise ValueError("HaFT rank must be positive.")
        factor_a = nn.Parameter(torch.randn(r_ab, self.in_features))
        factor_b = nn.Parameter(torch.randn(self.out_features, r_ab))
        if init_lora_weights:
            initializers = {"kaiming": lambda tensor: nn.init.kaiming_uniform_(tensor, a=math.sqrt(5)),
                            "zero": nn.init.zeros_}
            initializers[init_a](factor_a)
            initializers[init_b](factor_b)
        self.lora_A[adapter_name] = factor_a
        self.lora_B[adapter_name] = factor_b
        self.to(self.weight.device)


class Linear(nn.Linear, LoraLayer):
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r_ab: int = 8,
        fan_in_fan_out: bool = False,
        init_a: str = "kaiming",
        init_b: str = "zero",
        init_lora_weights: bool = True,
        haft: int = 0,
        haft_normalize: bool = False,
        haft_normalize_no_dm: bool = False,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, in_features, out_features)
        self.weight.requires_grad = False
        self.haft = haft
        self.haft_normalize = haft_normalize
        self.haft_normalize_no_dm = haft_normalize_no_dm
        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, r_ab, init_a, init_b, init_lora_weights)
        self.active_adapter = adapter_name

    def _compute_W_power_k(self):
        """Preserve the weight scaling stored in HaFT checkpoints."""
        W_pow_k = self.weight.pow(self.haft)
        normalize = getattr(self, "haft_normalize", False)
        normalize_no_dm = getattr(self, "haft_normalize_no_dm", False)
        if not normalize and not normalize_no_dm:
            return W_pow_k
        # Divide by detached Frobenius norm. If haft_normalize_no_dm is set
        # we stop here (||W_k||_F = 1). Otherwise (plain haft_normalize) we
        # additionally multiply by sqrt(d*m) so RMS(entry) = 1.
        d, m = W_pow_k.shape
        fnorm = W_pow_k.detach().norm(p="fro").clamp_min(1e-12)
        if normalize_no_dm:
            scale = 1.0 / fnorm
        else:
            scale = (float(d * m) ** 0.5) / fnorm
        return W_pow_k * scale

    @staticmethod
    def _gather_sharded(parameters):
        if not any(hasattr(parameter, "ds_id") for parameter in parameters):
            return nullcontext()
        import deepspeed

        return deepspeed.zero.GatheredParameters(parameters, modifier_rank=None)

    def _delta_weight(self, factor_a, factor_b):
        product = torch.mm(factor_a.T, factor_b.T)
        return self._compute_W_power_k() * transpose(product.T, self.fan_in_fan_out)

    def merge(self):
        if self.active_adapter not in self.lora_A:
            return
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        factor_a = self.lora_A[self.active_adapter]
        factor_b = self.lora_B[self.active_adapter]
        with self._gather_sharded([self.weight, factor_a, factor_b]), torch.no_grad():
            delta = self._delta_weight(factor_a.to(self.weight.dtype), factor_b.to(self.weight.dtype))
            self._merge_delta_ab = delta.clone()
            self.weight.add_(delta)
        self.merged = True

    def unmerge(self):
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        with self._gather_sharded([self.weight]), torch.no_grad():
            self.weight.sub_(self._merge_delta_ab)
            self._merge_delta_ab = None
        self.merged = False

    def forward(self, x: torch.Tensor):
        if self.disable_adapters and self.merged:
            self.unmerge()
        if self.disable_adapters or self.merged or self.active_adapter not in self.lora_A:
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        factor_a = self.lora_A[self.active_adapter]
        factor_b = self.lora_B[self.active_adapter]
        weight = self.weight + self._delta_weight(factor_a, factor_b)
        result = F.linear(x.to(factor_a.dtype), transpose(weight, self.fan_in_fan_out), bias=self.bias)
        return result.to(x.dtype)
