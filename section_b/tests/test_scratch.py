"""Tests for the from-scratch LoRALinear layer.   pytest -q tests/test_scratch.py"""
import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratch import LoRALinear  # noqa: E402


def make(in_f=12, out_f=7, r=4, alpha=8, bias=True, train_b=True):
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(in_f, out_f, bias=bias), r, alpha)
    if train_b:                                   # B starts at zero; give it values as training would
        with torch.no_grad():
            layer.lora_B.normal_()
    return layer


def test_shapes_init_and_frozen_base():
    base = nn.Linear(12, 7)
    layer = LoRALinear(base, r=4, alpha=8)
    assert layer.lora_A.shape == (4, 12) and layer.lora_B.shape == (7, 4)
    assert torch.count_nonzero(layer.lora_B) == 0 and torch.count_nonzero(layer.lora_A) > 0
    assert not base.weight.requires_grad and not base.bias.requires_grad
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 4 * (12 + 7)


def test_starts_as_identity_to_the_base_layer():
    layer = make(train_b=False)
    x = torch.randn(5, 12)
    assert torch.allclose(layer(x), layer.base(x), atol=1e-7)


def test_forward_matches_the_formula():
    layer = make()
    x = torch.randn(3, 5, 12)                     # works with extra leading dimensions
    expect = layer.base(x) + (8 / 4) * x @ layer.lora_A.T @ layer.lora_B.T
    assert torch.allclose(layer(x), expect, atol=1e-6)
    assert layer.scaling == 2.0


def test_merge_and_unmerge_keep_the_output():
    layer = make()
    x = torch.randn(6, 12)
    w0 = layer.base.weight.clone()
    y0 = layer(x)
    layer.merge()
    assert layer.merged and not torch.allclose(layer.base.weight, w0)
    assert torch.allclose(layer(x), y0, atol=1e-5)
    assert torch.allclose(layer.base(x), y0, atol=1e-5)          # the update is now inside the base weight
    layer.unmerge()
    assert not layer.merged and torch.allclose(layer.base.weight, w0, atol=1e-6)
    assert torch.allclose(layer(x), y0, atol=1e-5)


def test_merge_twice_does_not_add_twice():
    layer = make()
    x = torch.randn(6, 12)
    y0 = layer(x)
    layer.merge(); layer.merge()
    assert torch.allclose(layer(x), y0, atol=1e-5)
    layer.unmerge(); layer.unmerge()
    assert torch.allclose(layer(x), y0, atol=1e-5)


def test_only_adapter_gets_gradients_and_training_changes_output():
    layer = make(train_b=False)
    before = copy.deepcopy(layer.base.state_dict())
    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    x, target = torch.randn(16, 12), torch.randn(16, 7)
    for _ in range(5):
        opt.zero_grad()
        loss = ((layer(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
    assert layer.base.weight.grad is None
    assert all(torch.equal(before[k], v) for k, v in layer.base.state_dict().items())
    assert torch.count_nonzero(layer.lora_B) > 0                  # B moved away from zero
    assert not torch.allclose(layer(x), layer.base(x))


def test_no_bias_dtype_and_bad_rank():
    layer = make(bias=False)
    assert layer(torch.randn(2, 12)).shape == (2, 7)
    d = LoRALinear(nn.Linear(4, 3).double(), 2, 4)
    assert d.lora_A.dtype == torch.float64 and d(torch.randn(2, 4, dtype=torch.float64)).dtype == torch.float64
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 3), 0, 4)


def test_parameter_count_matches_answers_md():
    """Q1 of answers.md, checked with real layers: 329,728 LoRA parameters per layer at r = 8."""
    h, kv, mlp = 1536, 2 * 128, 8960
    shapes = [(h, h), (h, kv), (h, kv), (h, h), (h, mlp), (h, mlp), (mlp, h)]     # q k v o gate up down
    total = sum(sum(p.numel() for p in LoRALinear(nn.Linear(i, o, bias=False), 8, 16).parameters() if p.requires_grad) for i, o in shapes)
    assert total == 329_728 and total * 28 == 9_232_384
