import torch
import torch.nn as nn
import math
from typing import Optional


class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) — scratch se implementation.
    Original weight W frozen rahta hai.
    Sirf A (d×r) aur B (r×k) train hote hain — 0.1% parameters.
    
    Forward: y = xW^T + x(AB)^T * (alpha/r)
    """

    def __init__(self, linear: nn.Linear, r: int = 16, alpha: int = 32,
                 dropout: float = 0.05):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Original frozen weights
        self.weight = linear.weight
        self.bias = linear.bias

        in_features = linear.in_features
        out_features = linear.out_features

        # LoRA matrices — trainable
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_dropout = nn.Dropout(dropout)

        # Kaiming init for A, zeros for B (so initial delta = 0)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze original weight
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original forward
        result = nn.functional.linear(x, self.weight, self.bias)
        # LoRA delta
        lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        return result + lora_out * self.scaling

    def merge_weights(self):
        """LoRA weights ko original me merge karo (inference speedup)"""
        with torch.no_grad():
            self.weight.data += (self.lora_B @ self.lora_A) * self.scaling
        self.lora_A.requires_grad = False
        self.lora_B.requires_grad = False


def apply_lora(model: nn.Module, r: int = 16, alpha: int = 32,
               dropout: float = 0.05,
               target_modules: list = None) -> nn.Module:
    """
    Model ke target layers me LoRA inject karo.
    Default targets: q_proj, v_proj (attention projections)
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    replaced = 0
    for name, module in model.named_modules():
        for target in target_modules:
            if name.endswith(target) and isinstance(module, nn.Linear):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = model.get_submodule(parent_name)
                setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha,
                                                        dropout=dropout))
                replaced += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA applied to {replaced} layers | "
          f"trainable: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)")
    return model


def freeze_base_model(model: nn.Module):
    """Base model freeze karo — sirf LoRA params train honge"""
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False


def get_lora_state_dict(model: nn.Module) -> dict:
    """Sirf LoRA weights save karo (full model nahi)"""
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}
