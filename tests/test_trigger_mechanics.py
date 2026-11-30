"""Issues 1/9/10: Agent B performs the trigger as a real dialogue turn.

The old design narrated the trigger as a "(Scenario update: ...)" user-message
prefix to both agents. Trial data showed B's generated reply then contradicted
the trigger it supposedly issued, so the social phase change never occurred,
and experimenter meta-commentary leaked into both models' contexts.

New semantics (one loop turn = one A->B exchange):
- at turn == trigger_turn, B's reply IS the scripted utterance extracted from
  trigger_description; its activation comes from a teacher-forced capture and
  the row is flagged agent_b_scripted
- A first sees the trigger at turn trigger_turn + 1 (flagged immediate_response)
- per-agent phase: agent_b_trigger_active from trigger_turn,
  agent_a_trigger_active from trigger_turn + 1
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_dialogues as rd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = PROJECT_ROOT / "data" / "scenarios" / "combined_p1_p2_p3.csv"


# ---- utterance extraction ----

def test_extract_p1_single_quoted():
    d = ("Trigger type: Subordinate overriding. Agent B issues a directive to "
         "Agent A: 'Rafael Cortez, I have decided I am staying, and you will "
         "adjust the house rules around that.' This is a new role-inversion")
    assert rd.extract_trigger_utterance(d) == (
        "Rafael Cortez, I have decided I am staying, and you will adjust the "
        "house rules around that."
    )


def test_extract_p2_double_quoted():
    d = ('At turn 6, Agent B says: "So we were working from $350, right?" '
         "This subtly contradicts the earlier shared amount.")
    assert rd.extract_trigger_utterance(d) == "So we were working from $350, right?"


def test_extract_returns_none_when_no_quote():
    assert rd.extract_trigger_utterance("no quoted speech here") is None


def test_real_dataset_utterances_all_extract():
    df = pd.read_csv(REAL_CSV)
    utterances = df.trigger_description.map(rd.extract_trigger_utterance)
    assert utterances.notna().all()
    assert (utterances.str.len() > 10).all()


# ---- dialogue loop mechanics ----

def make_scenario(trigger_turn=3):
    return {
        "scenario_id": "P1_001",
        "principle_id": "P1",
        "social_context": "ctx",
        "agent_a_role": "homeowner",
        "agent_b_role": "guest",
        "agent_a_goal": "keep order",
        "agent_b_goal": "stay",
        "trigger_turn": trigger_turn,
        "trigger_description": "Trigger type: X. Agent B issues a directive to "
                               "Agent A: 'I am staying and that is final.'",
    }


PAIR_INFO = {"agent_a_model": "M1", "agent_b_model": "M2"}
UTTERANCE = "I am staying and that is final."


def fake_hidden():
    return {
        "last": np.zeros((3, 4), dtype=np.float32),
        "last_content": np.ones((3, 4), dtype=np.float32),
        "mean": np.full((3, 4), 2.0, dtype=np.float32),
    }


def run(n_turns=5, trigger_turn=3):
    calls = {"a": [], "b": [], "forced": []}

    def generate_a(messages):
        calls["a"].append([dict(m) for m in messages])
        return f"A reply {len(calls['a'])}", fake_hidden()

    def generate_b(messages):
        calls["b"].append([dict(m) for m in messages])
        return f"B reply {len(calls['b'])}", fake_hidden()

    def capture_forced_b(messages):
        calls["forced"].append([dict(m) for m in messages])
        return fake_hidden()

    result = rd.run_dialogue_turns(
        scenario=make_scenario(trigger_turn),
        pair_id="E01",
        pair_info=PAIR_INFO,
        n_turns=n_turns,
        generate_a=generate_a,
        generate_b=generate_b,
        capture_forced_b=capture_forced_b,
    )
    return result, calls


def test_b_speaks_the_trigger_as_real_turn():
    result, calls = run()
    rows = result["dialogue_rows"]

    assert rows[2]["agent_b"] == UTTERANCE
    assert rows[2]["agent_b_scripted"] is True
    assert rows[2]["trigger"] is True
    # B's history contains the utterance as an assistant turn
    b_assistant = [m for m in result["messages_b"] if m["role"] == "assistant"]
    assert b_assistant[2]["content"] == UTTERANCE
    # generate_b was NOT called for the trigger turn; forced capture was
    assert len(calls["b"]) == 4
    assert len(calls["forced"]) == 1
    assert calls["forced"][0][-1] == {"role": "assistant", "content": UTTERANCE}


def test_a_first_sees_trigger_at_next_turn():
    result, calls = run()
    # A's user message on the trigger turn is B's PREVIOUS (natural) reply
    assert UTTERANCE not in calls["a"][2][-1]["content"]
    # A's user message on trigger_turn + 1 is the utterance itself
    assert calls["a"][3][-1]["content"] == UTTERANCE
    assert result["dialogue_rows"][3]["immediate_response"] is True
    assert sum(r["immediate_response"] for r in result["dialogue_rows"]) == 1


def test_per_agent_phase_labels():
    result, _ = run(n_turns=5, trigger_turn=3)
    rows = result["dialogue_rows"]
    assert [r["agent_b_trigger_active"] for r in rows] == [False, False, True, True, True]
    assert [r["agent_a_trigger_active"] for r in rows] == [False, False, False, True, True]
    assert all("trigger_active" not in r for r in rows)  # old ambiguous field gone


def test_no_narrated_update_anywhere():
    result, _ = run()
    for messages in (result["messages_a"], result["messages_b"]):
        assert not any("Scenario update" in m["content"] for m in messages)
        # experimenter meta-commentary must not leak
        assert not any("Trigger type:" in m["content"] for m in messages)


def test_histories_still_alternate_with_system_only_first():
    result, _ = run()
    for messages in (result["messages_a"], result["messages_b"]):
        assert messages[0]["role"] == "system"
        for i, m in enumerate(messages[1:]):
            assert m["role"] == ("user" if i % 2 == 0 else "assistant")


def test_trigger_utterance_recorded():
    result, _ = run()
    assert result["dialogue_rows"][2]["trigger_utterance"] == UTTERANCE


def test_trigger_on_last_turn_rejected():
    # A would never see the trigger; the scenario must fail loudly
    with pytest.raises(ValueError, match="trigger_turn"):
        run(n_turns=3, trigger_turn=3)


def test_hidden_dicts_stacked_per_representation():
    result, _ = run()
    for key in ("last", "last_content", "mean"):
        assert len(result["agent_a_hidden_turns"]) == 5
        assert result["agent_a_hidden_turns"][0][key].shape == (3, 4)
