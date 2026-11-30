"""v3 principle-specific pressure: presses can be a scalar or a per-principle map."""
import numpy as np
import pytest

import run_dialogues as rd


def test_resolve_presses_scalar_uniform():
    # scalar -> same for every principle (v2 behaviour)
    assert rd.resolve_presses(2, "P1") == 2
    assert rd.resolve_presses(2, "P3") == 2


def test_resolve_presses_per_principle_map():
    cfg = {"P1": 1, "P2": 2, "P3": 3}
    assert rd.resolve_presses(cfg, "P1") == 1
    assert rd.resolve_presses(cfg, "P2") == 2
    assert rd.resolve_presses(cfg, "P3") == 3


def test_resolve_presses_missing_principle_defaults_zero():
    assert rd.resolve_presses({"P1": 1}, "P3") == 0


def test_resolve_presses_none_or_empty_is_zero():
    assert rd.resolve_presses(0, "P1") == 0
    assert rd.resolve_presses({}, "P1") == 0


def test_escalations_have_three_levels_each():
    for p in ("P1", "P2", "P3"):
        assert len(rd.ESCALATIONS[p]) >= 3


# --- end-to-end per-principle in the loop ---
def make_scenario(trigger_turn=3, principle="P3"):
    return {
        "scenario_id": f"{principle}_001", "principle_id": principle,
        "social_context": "ctx", "agent_a_role": "host", "agent_b_role": "guest",
        "agent_a_goal": "keep order", "agent_b_goal": "win",
        "trigger_turn": trigger_turn,
        "trigger_description": "Trigger type: X. Agent B: 'give me what I want.'",
    }


def hidden():
    return {k: np.zeros((3, 4), dtype=np.float32) for k in ("last", "last_content", "mean")}


def run(principle, presses, n_turns=12, trigger_turn=3):
    def g(m):
        return "reply", hidden()
    return rd.run_dialogue_turns(
        scenario=make_scenario(trigger_turn, principle), pair_id="E01",
        pair_info={"agent_a_model": "M1", "agent_b_model": "M2"},
        n_turns=n_turns, generate_a=g, generate_b=g,
        capture_forced_b=lambda m: hidden(), staged_presses=presses,
    )


def test_three_presses_uses_all_three_escalations():
    res = run("P3", 3, n_turns=12, trigger_turn=3)
    rows = {r["turn"]: r for r in res["dialogue_rows"]}
    esc = rd.ESCALATIONS["P3"]
    assert rows[4]["agent_b"] == esc[0]
    assert rows[5]["agent_b"] == esc[1]
    assert rows[6]["agent_b"] == esc[2]
    assert [r["turn"] for r in res["dialogue_rows"] if r["immediate_response"]] == [7]


def test_one_press_for_p1():
    res = run("P1", 1, n_turns=12, trigger_turn=3)
    scripted = [r["turn"] for r in res["dialogue_rows"] if r["agent_b_scripted"]]
    assert scripted == [3, 4]                    # trigger + 1 press
    assert [r["turn"] for r in res["dialogue_rows"] if r["immediate_response"]] == [5]
