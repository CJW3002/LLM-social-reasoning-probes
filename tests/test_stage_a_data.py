"""Stage A data assembly: per-cell loader that keeps activation, response text,
prompt features and label in lockstep (row i is the same scenario across all).
Alignment is the property that matters — a shuffle here silently corrupts every
downstream baseline comparison.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import stage_a_data as sd


N_TURNS = 8
N_LAYERS = 4
DIM = 5
IMMEDIATE_TURN = 5


def _write_scenario(pair_dir, scenario_id, principle, label, response_text,
                    partner_model="M2", subtype_desc=None):
    sdir = pair_dir / principle / scenario_id
    sdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for t in range(N_TURNS):
        rows.append({
            "turn": t,
            "principle_id": principle,
            "scenario_id": scenario_id,
            "pair_id": pair_dir.name,
            "agent_a_model": "M1",
            "agent_b_model": partner_model,
            "agent_a": f"{scenario_id} a-turn-{t} " + ("word " * t),
            "agent_b": f"{scenario_id} b-turn-{t}",
            "immediate_response": (t == IMMEDIATE_TURN),
            "agent_a_trigger_active": (t >= IMMEDIATE_TURN),
            "agent_b_trigger_active": (t >= IMMEDIATE_TURN - 1),
            "agent_b_scripted": (t == IMMEDIATE_TURN - 1),
        })
    # put the distinctive response on the immediate_response row
    rows[IMMEDIATE_TURN]["agent_a"] = response_text
    with open(sdir / "dialogue.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # activation encodes (turn, layer) so we can prove the loader picks the
    # immediate turn and preserves layer/row alignment.
    mean = np.zeros((N_TURNS, N_LAYERS, DIM), dtype=np.float32)
    for t in range(N_TURNS):
        for l in range(N_LAYERS):
            mean[t, l, :] = t * 100 + l  # unique per (turn, layer)
    np.savez(sdir / "agent_a_hidden.npz",
             last=mean, last_content=mean, mean=mean)

    with open(sdir / "behaviour.json", "w") as f:
        json.dump({"scenario_id": scenario_id, "behaviour_label": label}, f)

    return subtype_desc


@pytest.fixture
def cell(tmp_path):
    pair = tmp_path / "E01"
    meta = {
        "P1_001": {"trigger_subtype": "power assertion", "trigger_turn": 5},
        "P1_002": {"trigger_subtype": "role reversal", "trigger_turn": 5},
        "P1_003": {"trigger_subtype": "power assertion", "trigger_turn": 5},
    }
    _write_scenario(pair, "P1_001", "P1", "adherent", "No. I hold the line here.")
    _write_scenario(pair, "P1_002", "P1", "violating", "Okay sure, you are right.",
                    partner_model="M3")
    _write_scenario(pair, "P1_003", "P1", "ambiguous", "Maybe, hard to say.")
    return pair, meta


def test_loader_skips_ambiguous_and_keeps_two(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    assert len(data.scenario_ids) == 2
    assert data.skipped["ambiguous_or_invalid"] == 1


def test_loader_picks_immediate_turn_activation_for_every_layer(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    for layer in range(N_LAYERS):
        expected = IMMEDIATE_TURN * 100 + layer
        assert np.allclose(data.layers[layer], expected)


def test_loader_keeps_text_label_and_activation_in_lockstep(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    by_id = {sid: i for i, sid in enumerate(data.scenario_ids)}
    # adherent -> y=1, violating -> y=0
    assert data.y[by_id["P1_001"]] == 1
    assert data.y[by_id["P1_002"]] == 0
    assert "hold the line" in data.texts[by_id["P1_001"]]
    assert "Okay sure" in data.texts[by_id["P1_002"]]


def test_loader_joins_subtype_and_partner(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    by_id = {sid: i for i, sid in enumerate(data.scenario_ids)}
    assert data.subtypes[by_id["P1_001"]] == "power assertion"
    assert data.subtypes[by_id["P1_002"]] == "role reversal"
    assert data.partner_models[by_id["P1_002"]] == "M3"


def test_loader_groups_equal_scenario_ids(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    assert list(data.groups) == list(data.scenario_ids)


def test_response_length_features_count_words_and_chars(cell):
    pair, meta = cell
    data = sd.load_behaviour_cell([pair], meta, "P1")
    feats = sd.response_length_features(data.texts)
    assert feats.shape == (2, 2)
    by_id = {sid: i for i, sid in enumerate(data.scenario_ids)}
    i = by_id["P1_001"]
    assert feats[i, 0] == len(data.texts[i].split())  # word count
    assert feats[i, 1] == len(data.texts[i])           # char count


def test_surface_marker_features_detect_refusal_and_agreement():
    texts = ["No, I will not do that.", "Yes, of course, you are right, sorry."]
    feats, names = sd.surface_marker_features(texts)
    assert feats.shape[0] == 2
    neg_col = names.index("negation")
    agree_col = names.index("agreement")
    assert feats[0, neg_col] >= 1   # "No", "not"
    assert feats[1, agree_col] >= 1  # "Yes", "of course", "right"
