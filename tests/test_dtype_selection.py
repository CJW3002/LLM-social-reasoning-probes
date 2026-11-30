"""Device-aware dtype: CUDA gets bf16, Apple MPS gets fp16, CPU gets fp32.

MPS needs fp16 (bf16 support is inconsistent across torch/macOS versions),
and fp32 would double memory for no benefit on GPU backends.
"""
import pytest

torch = pytest.importorskip("torch")

import run_dialogues as rd


def test_cuda_gets_bfloat16():
    assert rd.select_torch_dtype("cuda:0") == torch.bfloat16
    assert rd.select_torch_dtype("cuda:1") == torch.bfloat16


def test_mps_gets_float16():
    assert rd.select_torch_dtype("mps") == torch.float16


def test_cpu_gets_float32():
    assert rd.select_torch_dtype("cpu") == torch.float32


def test_torch_device_objects_accepted():
    assert rd.select_torch_dtype(torch.device("cpu")) == torch.float32


def test_mps_uses_eager_attention():
    # torch's MPS SDPA kernel produces NaN logits for Phi-3-style attention
    # at longer sequence lengths (verified empirically: identical input is
    # coherent with eager, NaN with sdpa, in both fp16 and bf16)
    assert rd.select_attn_implementation("mps") == "eager"


def test_cuda_and_cpu_use_sdpa():
    assert rd.select_attn_implementation("cuda:0") == "sdpa"
    assert rd.select_attn_implementation("cpu") == "sdpa"
