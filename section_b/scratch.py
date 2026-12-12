"""LoRALinear written from scratch in plain PyTorch (no peft)."""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x @ A.T @ B.T, with the base layer frozen and no dropout."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        if r <= 0:
            raise ValueError("r must be a positive integer")
        self.base, self.r, self.alpha, self.scaling = base, r, alpha, alpha / r
        for p in self.base.parameters():          # weight and bias stay frozen
            p.requires_grad_(False)
        kw = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, **kw))      # r x in_features, random
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, **kw))     # out_features x r, zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        """The low-rank update in the shape of base.weight (out_features x in_features)."""
        return self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:                           # the update already lives in base.weight
            return out
        return out + self.scaling * (x @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merge(self) -> "LoRALinear":
        if not self.merged:                       # calling merge() twice must not add twice
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True
        return self

    @torch.no_grad()
    def unmerge(self) -> "LoRALinear":
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False
        return self
