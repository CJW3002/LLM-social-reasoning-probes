"""Fix 2 (cluster-only): template fallback must be reported, not silent.

These tests need torch, so they are skipped on laptops and run by the
cluster environment (where the HF backend actually executes).
"""
import pytest

torch = pytest.importorskip("torch")

import run_dialogues as rd


class TemplateTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt, return_tensors, **kwargs):
        return torch.tensor([[1, 2, 3]])


class BrokenTemplateTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        raise ValueError("System role not supported")

    def __call__(self, text, return_tensors):
        return {"input_ids": torch.tensor([[9, 9]])}


MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hi"},
]


def test_template_path_reports_no_fallback():
    input_ids, used_fallback = rd.apply_chat_template_safely(
        TemplateTokenizer(), MESSAGES, "cpu"
    )
    assert used_fallback is False
    assert input_ids.shape == (1, 3)


def test_fallback_path_is_flagged():
    input_ids, used_fallback = rd.apply_chat_template_safely(
        BrokenTemplateTokenizer(), MESSAGES, "cpu"
    )
    assert used_fallback is True
    assert input_ids.shape == (1, 2)
