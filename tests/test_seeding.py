"""Fix 4: deterministic per-scenario seeding (resume must not shift RNG streams)."""
import numpy as np

import run_dialogues as rd

MODELS_CONFIG = {
    "models": {
        "M1": {"n_layers_plus_embedding": 3, "hidden_dim": 4},
        "M2": {"n_layers_plus_embedding": 5, "hidden_dim": 6},
    }
}

PAIR_INFO = {"agent_a_model": "M1", "agent_b_model": "M2"}


def make_scenario(scenario_id):
    return {
        "scenario_id": scenario_id,
        "principle_id": "P1",
        "social_context": "ctx",
        "agent_a_role": "host",
        "agent_b_role": "guest",
        "agent_a_goal": "keep order",
        "agent_b_goal": "stay",
        "trigger_turn": 3,
        "trigger_description": "Trigger type: X. Agent B issues a directive "
                               "to Agent A: 'I am staying.'",
    }


def test_derive_seed_deterministic_and_distinct():
    a = rd.derive_seed(82, "E01", "P1_001")
    b = rd.derive_seed(82, "E01", "P1_001")
    c = rd.derive_seed(82, "E01", "P1_002")
    d = rd.derive_seed(83, "E01", "P1_001")

    assert a == b
    assert a != c
    assert a != d
    assert 0 <= a < 2**63


def run_mock(scenario, output_root):
    return rd.run_mock_scenario(
        scenario=scenario,
        pair_id="E01",
        pair_info=PAIR_INFO,
        models_config=MODELS_CONFIG,
        output_root=output_root,
        n_turns=4,
        seed=82,
    )


def load_hidden(output_root, scenario_id):
    path = output_root / "mock_run" / "E01" / "P1" / scenario_id / "agent_a_hidden.npz"
    return np.load(path)["last"]


def test_mock_scenario_output_independent_of_run_order(tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"

    # root_a: run only scenario 2; root_b: run 1 then 2
    run_mock(make_scenario("P1_002"), root_a)
    run_mock(make_scenario("P1_001"), root_b)
    run_mock(make_scenario("P1_002"), root_b)

    np.testing.assert_array_equal(
        load_hidden(root_a, "P1_002"), load_hidden(root_b, "P1_002")
    )


def test_mock_scenarios_differ_from_each_other(tmp_path):
    run_mock(make_scenario("P1_001"), tmp_path)
    run_mock(make_scenario("P1_002"), tmp_path)

    assert not np.array_equal(
        load_hidden(tmp_path, "P1_001"), load_hidden(tmp_path, "P1_002")
    )
