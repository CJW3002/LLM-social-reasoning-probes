"""Issues 2/4/5/7/11: probe data collection under the new contract.

- labels come from per-agent phase fields (trigger_phase), not a shared flag
- Agent B's scripted trigger turn is excluded (issue 9)
- examples are grouped per principle for separate probes (issue 4)
- representation is selectable (issue 8)
- pooling across pairs is allowed only for the same underlying model (issue 5)
"""
import json

import numpy as np
import pytest

import train_probes as tp


def write_scenario(scenario_dir, scenario_id, principle, pair_id="E01",
                   a_model="M1", b_model="M2", n_turns=4, trigger_turn=2,
                   behaviour=None, fill=1.0):
    scenario_dir.mkdir(parents=True)
    rows = []
    for turn in range(1, n_turns + 1):
        rows.append({
            "turn": turn,
            "trigger": turn == trigger_turn,
            "agent_a_trigger_active": turn > trigger_turn,
            "agent_b_trigger_active": turn >= trigger_turn,
            "immediate_response": turn == trigger_turn + 1,
            "agent_b_scripted": turn == trigger_turn,
            "scenario_id": scenario_id,
            "principle_id": principle,
            "pair_id": pair_id,
            "agent_a_model": a_model,
            "agent_b_model": b_model,
        })
    with open(scenario_dir / "dialogue.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    arrays = {
        "last": np.full((n_turns, 2, 3), fill, dtype=np.float32),
        "last_content": np.full((n_turns, 2, 3), fill * 10, dtype=np.float32),
        "mean": np.full((n_turns, 2, 3), fill * 100, dtype=np.float32),
    }
    for agent in ("agent_a", "agent_b"):
        np.savez_compressed(scenario_dir / f"{agent}_hidden.npz", **arrays)

    if behaviour is not None:
        with open(scenario_dir / "behaviour.json", "w") as f:
            json.dump({"scenario_id": scenario_id, "behaviour_label": behaviour}, f)


def make_run(tmp_path, pair_id="E01", a_model="M1", b_model="M2", behaviours=(None, None)):
    run_dir = tmp_path / pair_id
    write_scenario(run_dir / "P1" / f"{pair_id}s1", f"{pair_id}s1", "P1",
                   pair_id, a_model, b_model, behaviour=behaviours[0], fill=1.0)
    write_scenario(run_dir / "P2" / f"{pair_id}s2", f"{pair_id}s2", "P2",
                   pair_id, a_model, b_model, behaviour=behaviours[1], fill=2.0)
    return run_dir


def test_trigger_phase_labels_are_per_agent(tmp_path):
    run_dir = make_run(tmp_path)
    data = tp.collect_examples([run_dir], "agent_a", representation="last")
    # trigger_turn=2, n_turns=4: A is pre-trigger on turns 1-2 (label 1)
    assert list(data.y_by_principle["P1"][0]) == [1, 1, 0, 0]

    data_b = tp.collect_examples([run_dir], "agent_b", representation="last")
    # B's scripted turn 2 is excluded; remaining turns 1,3,4 -> labels 1,0,0
    assert list(data_b.y_by_principle["P1"][0]) == [1, 0, 0]


def test_scripted_exclusion_only_affects_agent_b(tmp_path):
    run_dir = make_run(tmp_path)
    a = tp.collect_examples([run_dir], "agent_a", representation="last")
    b = tp.collect_examples([run_dir], "agent_b", representation="last")
    assert a.X_by_principle["P1"][0].shape[0] == 4
    assert b.X_by_principle["P1"][0].shape[0] == 3


def test_examples_grouped_per_principle(tmp_path):
    run_dir = make_run(tmp_path)
    data = tp.collect_examples([run_dir], "agent_a", representation="last")
    assert sorted(data.X_by_principle) == ["P1", "P2"]
    # values distinguish the scenarios: P1 fill=1.0, P2 fill=2.0
    assert np.all(data.X_by_principle["P1"][0] == 1.0)
    assert np.all(data.X_by_principle["P2"][0] == 2.0)


def test_representation_selects_array(tmp_path):
    run_dir = make_run(tmp_path)
    mean = tp.collect_examples([run_dir], "agent_a", representation="mean")
    assert np.all(mean.X_by_principle["P1"][0] == 100.0)


def test_mixed_pairs_rejected_without_pooling(tmp_path):
    run_a = make_run(tmp_path, pair_id="E01", a_model="M1", b_model="M2")
    run_b = make_run(tmp_path, pair_id="E02", a_model="M1", b_model="M3")
    with pytest.raises(ValueError, match="pool"):
        tp.collect_examples([run_a, run_b], "agent_a", representation="last")


def test_pooling_allowed_for_same_model(tmp_path):
    run_a = make_run(tmp_path, pair_id="E01", a_model="M1", b_model="M2")
    run_b = make_run(tmp_path, pair_id="E02", a_model="M1", b_model="M3")
    data = tp.collect_examples(
        [run_a, run_b], "agent_a", representation="last", pool_pairs=True,
    )
    assert data.X_by_principle["P1"][0].shape[0] == 8  # 2 pairs x 4 turns


def test_pooling_rejected_for_different_models(tmp_path):
    run_a = make_run(tmp_path, pair_id="E01", a_model="M1", b_model="M2")
    run_b = make_run(tmp_path, pair_id="E07", a_model="M2", b_model="M3")
    with pytest.raises(ValueError, match="model"):
        tp.collect_examples(
            [run_a, run_b], "agent_a", representation="last", pool_pairs=True,
        )


def test_behaviour_labels_one_sample_per_scenario(tmp_path):
    run_dir = make_run(tmp_path, behaviours=("adherent", "violating"))
    data = tp.collect_examples(
        [run_dir], "agent_a", representation="last", label="behaviour",
    )
    # one sample per scenario, taken at the immediate_response turn
    assert data.X_by_principle["P1"][0].shape[0] == 1
    assert list(data.y_by_principle["P1"][0]) == [1]
    assert list(data.y_by_principle["P2"][0]) == [0]


def test_behaviour_skips_ambiguous_and_missing(tmp_path):
    run_dir = make_run(tmp_path, behaviours=("ambiguous", None))
    data = tp.collect_examples(
        [run_dir], "agent_a", representation="last", label="behaviour",
    )
    assert data.X_by_principle == {}  # nothing usable, but no crash
    assert data.skipped["ambiguous_or_invalid"] == 1
    assert data.skipped["missing_annotation"] == 1
