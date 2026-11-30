"""Gate 1: temporal activation capture.

New per-turn representations beyond the response mean/last-content: the
prompt-end state (before Agent A generates a token) and early-generation states
(first content token, mean of first 4 / first 8). The leakage-critical property
is that each key spans exactly the intended tokens — prompt_end must contain no
generated token, the response mean must contain no prompt token, and early means
must never average more than their window or leak padding.

hidden_representations is pure (torch tensors -> numpy dict), so these are unit
tests over synthetic hidden states with known values.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import run_dialogues as rd


HIDDEN_DIM = 3
N_LAYERS = 4  # layers + embedding


def make_hidden_states(seq_len):
    """Tuple of per-layer tensors shaped [1, seq_len, hidden_dim].

    Value at (layer l, position p) is p*10 + l for every hidden unit, so any
    extracted vector reveals exactly which position(s) it came from.
    """
    layers = []
    for l in range(N_LAYERS):
        t = torch.zeros(1, seq_len, HIDDEN_DIM)
        for p in range(seq_len):
            t[0, p, :] = p * 10 + l
        layers.append(t)
    return tuple(layers)


def layer_values(arr):
    """arr is (n_layers, hidden_dim); every unit in a layer is equal, so return
    the per-layer scalar column."""
    return arr[:, 0]


# prompt occupies positions 0..4, generation 5..9; all generated are non-special
PROMPT_END = 4
CONTENT = [5, 6, 7, 8, 9]


def test_v2_schema_exposes_all_seven_keys():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    assert set(reps) == {
        "last", "last_content", "mean",
        "prompt_end", "early_first_content", "early_mean_4", "early_mean_8",
    }
    for v in reps.values():
        assert v.shape == (N_LAYERS, HIDDEN_DIM)


def test_prompt_end_is_last_prompt_token_and_no_response_token():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    # position 4 -> value 40 + layer; must not be any content position (>=50)
    assert np.allclose(layer_values(reps["prompt_end"]), [40, 41, 42, 43])
    assert np.all(layer_values(reps["prompt_end"]) < 50)


def test_first_content_is_first_generated_nonspecial_token():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    # position 5 -> 50 + layer
    assert np.allclose(layer_values(reps["early_first_content"]), [50, 51, 52, 53])


def test_early_mean_4_averages_at_most_four_content_tokens():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    # mean of positions 5,6,7,8 -> 65 + layer
    assert np.allclose(layer_values(reps["early_mean_4"]), [65, 66, 67, 68])


def test_early_mean_8_averages_at_most_eight_content_tokens():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    # only 5 content tokens exist -> mean of 5..9 = 7 -> 70 + layer
    assert np.allclose(layer_values(reps["early_mean_8"]), [70, 71, 72, 73])


def test_response_mean_excludes_prompt_tokens():
    hs = make_hidden_states(10)
    reps = rd.hidden_representations(hs, CONTENT, prompt_end_index=PROMPT_END)
    # mean over content only (5..9) -> 70; would be < 70 if any prompt token leaked
    assert np.allclose(layer_values(reps["mean"]), [70, 71, 72, 73])


def test_short_response_early_means_use_available_tokens_without_padding():
    hs = make_hidden_states(8)
    content = [5, 6]  # only two generated content tokens
    reps = rd.hidden_representations(hs, content, prompt_end_index=PROMPT_END)
    # mean of just positions 5,6 -> 55; no padding pulled in
    assert np.allclose(layer_values(reps["early_mean_4"]), [55, 56, 57, 58])
    assert np.allclose(layer_values(reps["early_mean_8"]), [55, 56, 57, 58])
    assert np.allclose(layer_values(reps["early_first_content"]), [50, 51, 52, 53])


def test_no_content_positions_falls_back_without_crashing():
    hs = make_hidden_states(6)
    reps = rd.hidden_representations(hs, [], prompt_end_index=PROMPT_END)
    # every key defined; response-span keys fall back to last, prompt_end stands
    assert np.allclose(layer_values(reps["prompt_end"]), [40, 41, 42, 43])
    for k in ("mean", "last_content", "early_first_content", "early_mean_4", "early_mean_8"):
        assert reps[k].shape == (N_LAYERS, HIDDEN_DIM)


def test_representations_constant_includes_temporal_keys():
    for key in ("prompt_end", "early_first_content", "early_mean_4", "early_mean_8"):
        assert key in rd.REPRESENTATIONS


# --- schema versioning / resume guard ----------------------------------------

def test_activation_schema_version_is_defined_and_at_least_2():
    assert rd.ACTIVATION_SCHEMA_VERSION >= 2


def test_resume_rejects_incompatible_schema(tmp_path):
    # a directory written under the old schema (no version field == v1)
    (tmp_path / "metadata.json").write_text(json.dumps({"scenario_id": "P1_001"}))
    with pytest.raises(rd.SchemaMismatchError):
        rd.assert_activation_schema_compatible(tmp_path)


def test_resume_accepts_matching_schema(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps(
        {"scenario_id": "P1_001",
         "activation_schema_version": rd.ACTIVATION_SCHEMA_VERSION}))
    rd.assert_activation_schema_compatible(tmp_path)  # must not raise
