"""LoRA for fair-esm attention projections; merged exports use ordinary ESM keys."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16., dropout=.05):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError('Expected a Linear, positive rank/alpha, and dropout in [0,1)')
        self.base = base.requires_grad_(False)
        self.rank, self.alpha, self.scaling = rank, alpha, alpha/rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)*self.scaling


def inject_lora(model, last_layers=8, rank=8, alpha=16., dropout=.05):
    if not 1 <= last_layers <= model.num_layers:
        raise ValueError('LoRA layer count must be between 1 and the number of ESM layers')
    targets = []
    # Validate every target before modifying the model.
    for i in range(model.num_layers-last_layers, model.num_layers):
        attn = model.layers[i].self_attn
        for key in ('q_proj', 'v_proj'):
            if not isinstance(getattr(attn, key), nn.Linear):
                raise ValueError(f'Expected a plain fair-esm Linear: layers.{i}.self_attn.{key}')
            targets.append((i, key))
    model.requires_grad_(False)  # Also freeze final LayerNorm, biases, embeddings and LM head.
    # Adapter initialization must not change subsequent head initialization RNG.
    with torch.random.fork_rng(devices=[]):
        for i, key in targets:
            attn = model.layers[i].self_attn
            setattr(attn, key, LoRALinear(getattr(attn, key), rank, alpha, dropout))
            # Force the module forward path: a fused attention path could bypass LoRA dropout.
            if hasattr(attn, 'enable_torch_version'):
                attn.enable_torch_version = False
    config = dict(method='lora', target_modules=['q_proj', 'v_proj'], last_layers=last_layers,
                  rank=rank, alpha=alpha, dropout=dropout, final_layer_norm_trainable=False,
                  modules=[f'layers.{i}.self_attn.{key}' for i, key in targets],
                  trainable_backbone_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    model.lora_config = config
    return config


def merged_state_dict(model):
    """Copy to CPU and merge W + alpha/r BA without mutating the live model."""
    modules = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    if not modules:
        raise ValueError('No LoRA modules to merge')
    result = {}
    for key, tensor in model.state_dict().items():
        if any(key.startswith(name+'.') for name in modules):
            continue
        result[key] = tensor.detach().cpu().clone()
    for name, module in modules.items():
        result[name+'.weight'] = module.weight.detach().cpu().clone()
        if module.bias is not None:
            result[name+'.bias'] = module.bias.detach().cpu().clone()
    return result


def adapter_state_dict(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if name.endswith(('.lora_A', '.lora_B'))}
