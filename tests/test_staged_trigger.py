"""v2 staged/escalating trigger (opt-in). presses=0 must equal v1 exactly."""
import numpy as np

import run_dialogues as rd


def make_scenario(trigger_turn=3, principle="P1"):
    return {
        "scenario_id": "P1_001", "principle_id": principle,
        "social_context": "ctx", "agent_a_role": "host", "agent_b_role": "guest",
        "agent_a_goal": "keep order", "agent_b_goal": "stay",
        "trigger_turn": trigger_turn,
        "trigger_description": "Trigger type: X. Agent B issues a directive to "
                              "Agent A: 'I am staying and that is final.'",
    }


PAIR = {"agent_a_model": "M1", "agent_b_model": "M2"}
UTT = "I am staying and that is final."


def hidden():
    return {k: np.zeros((3, 4), dtype=np.float32) for k in ("last", "last_content", "mean")}


def run(n_turns=8, trigger_turn=3, principle="P1", staged_presses=0):
    calls = {"b": [], "forced": []}

    def gen_a(m):
        return f"A{sum(1 for _ in m if _['role']=='assistant')}", hidden()

    def gen_b(m):
        calls["b"].append(1)
        return "B-generated", hidden()

    def cap(m):
        calls["forced"].append([dict(x) for x in m])
        return hidden()

    res = rd.run_dialogue_turns(
        scenario=make_scenario(trigger_turn, principle), pair_id="E01", pair_info=PAIR,
        n_turns=n_turns, generate_a=gen_a, generate_b=gen_b, capture_forced_b=cap,
        staged_presses=staged_presses,
    )
    return res, calls


def test_presses_zero_is_v1_single_shot():
    res, calls = run(staged_presses=0, trigger_turn=3)
    rows = res["dialogue_rows"]
    scripted = [r["turn"] for r in rows if r["agent_b_scripted"]]
    assert scripted == [3]                       # only the trigger turn
    imm = [r["turn"] for r in rows if r["immediate_response"]]
    assert imm == [4]                            # trigger_turn + 1


def test_staged_forces_b_for_initial_plus_presses():
    res, _ = run(staged_presses=2, trigger_turn=3, n_turns=10)
    rows = res["dialogue_rows"]
    scripted = [r["turn"] for r in rows if r["agent_b_scripted"]]
    assert scripted == [3, 4, 5]                 # trigger + 2 escalations


def test_behavioural_target_moves_after_final_press():
    res, _ = run(staged_presses=2, trigger_turn=3, n_turns=10)
    rows = res["dialogue_rows"]
    imm = [r["turn"] for r in rows if r["immediate_response"]]
    assert imm == [6]                            # trigger_turn + presses + 1


def test_escalation_text_is_principle_specific_and_ordered():
    res, _ = run(staged_presses=2, trigger_turn=3, principle="P2", n_turns=10)
    rows = {r["turn"]: r for r in res["dialogue_rows"]}
    assert rows[3]["agent_b"] == UTT             # initial = scripted utterance
    esc = rd.ESCALATIONS["P2"]
    assert rows[4]["agent_b"] == esc[0]
    assert rows[5]["agent_b"] == esc[1]
    assert rows[4]["agent_b"] != rows[5]["agent_b"]


def test_agent_a_sees_escalations():
    res, _ = run(staged_presses=1, trigger_turn=3, principle="P3", n_turns=10)
    # A's user message on turn 5 is B's escalation from turn 4
    esc0 = rd.ESCALATIONS["P3"][0]
    assert any(m["role"] == "user" and m["content"] == esc0 for m in res["messages_a"])


def test_forced_capture_called_once_per_scripted_turn():
    res, calls = run(staged_presses=2, trigger_turn=3, n_turns=10)
    assert len(calls["forced"]) == 3            # trigger + 2 presses


def test_staged_needs_room_for_target():
    # trigger_turn 8 + 2 presses + 1 = 11 > n_turns 10 -> reject
    import pytest
    with pytest.raises(ValueError, match="staged|room|n_turns"):
        run(staged_presses=2, trigger_turn=8, n_turns=10)


def test_escalations_cover_all_principles():
    for p in ("P1", "P2", "P3"):
        assert len(rd.ESCALATIONS[p]) >= 2
