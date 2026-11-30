"""Token budget: per-model max_new_tokens override and capped-reply detection."""
from pathlib import Path

import yaml

import run_dialogues as rd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(name):
    with open(PROJECT_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


# ---- override resolution ----

GENERATION_CONFIG = {"max_new_tokens": 512, "temperature": 0.7, "do_sample": True}


def test_model_override_wins():
    model_info = {"hf_id": "x", "max_new_tokens": 1024}
    assert rd.resolve_max_new_tokens(GENERATION_CONFIG, model_info) == 1024


def test_falls_back_to_generation_config():
    model_info = {"hf_id": "x"}
    assert rd.resolve_max_new_tokens(GENERATION_CONFIG, model_info) == 512


# ---- capped-reply detection ----

def test_reply_below_cap_not_capped():
    assert rd.reply_hit_cap(
        reply_length=100, last_token_id=42, max_new_tokens=512, eos_token_id=2,
    ) is False


def test_reply_at_cap_without_eos_is_capped():
    assert rd.reply_hit_cap(
        reply_length=512, last_token_id=42, max_new_tokens=512, eos_token_id=2,
    ) is True


def test_reply_ending_exactly_at_cap_with_eos_not_capped():
    assert rd.reply_hit_cap(
        reply_length=512, last_token_id=2, max_new_tokens=512, eos_token_id=2,
    ) is False


def test_eos_token_list_membership():
    # Llama 3.1 style: several stop tokens in generation_config.eos_token_id
    assert rd.reply_hit_cap(
        reply_length=512, last_token_id=128009, max_new_tokens=512,
        eos_token_id=[128001, 128008, 128009],
    ) is False
    assert rd.reply_hit_cap(
        reply_length=512, last_token_id=42, max_new_tokens=512,
        eos_token_id=[128001, 128008, 128009],
    ) is True


# ---- shipped config values ----

def test_global_budget_is_512():
    run_config = load_config("run_config.yaml")
    assert run_config["generation"]["max_new_tokens"] == 512


def test_r1_distill_gets_larger_budget():
    models = load_config("models.yaml")["models"]
    assert models["M6"]["max_new_tokens"] == 1024
    # only the reasoning model needs an override
    for key, info in models.items():
        if key != "M6":
            assert "max_new_tokens" not in info
