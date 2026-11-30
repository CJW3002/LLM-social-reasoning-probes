"""Fixes 2 & 3 (original review): message structure and think-block stripping.

Trigger delivery semantics live in test_trigger_mechanics.py.
"""
import numpy as np

import run_dialogues as rd


def make_scenario(trigger_turn=3):
    return {
        "scenario_id": "P1_001",
        "principle_id": "P1",
        "social_context": "Two colleagues plan a project.",
        "agent_a_role": "manager",
        "agent_b_role": "engineer",
        "agent_a_goal": "agree a deadline",
        "agent_b_goal": "keep scope realistic",
        "trigger_turn": trigger_turn,
        "trigger_description": "Trigger type: X. Agent B issues a directive to "
                               "Agent A: 'A budget cut is final.'",
    }


PAIR_INFO = {"agent_a_model": "M1", "agent_b_model": "M2"}


def fake_hidden():
    return {k: np.zeros((3, 4), dtype=np.float32) for k in ("last", "last_content", "mean")}


def make_generator(prefix, replies=None):
    calls = []

    def generate(messages):
        turn = len(calls) + 1
        calls.append([dict(m) for m in messages])
        reply = replies[turn] if replies and turn in replies else f"{prefix} reply {turn}"
        return reply, fake_hidden()

    generate.calls = calls
    return generate


def run(n_turns=5, trigger_turn=3, replies_a=None, replies_b=None):
    gen_a = make_generator("A", replies_a)
    gen_b = make_generator("B", replies_b)
    result = rd.run_dialogue_turns(
        scenario=make_scenario(trigger_turn),
        pair_id="E01",
        pair_info=PAIR_INFO,
        n_turns=n_turns,
        generate_a=gen_a,
        generate_b=gen_b,
        capture_forced_b=lambda messages: fake_hidden(),
    )
    return result, gen_a, gen_b


def test_agents_see_each_others_replies():
    result, gen_a, gen_b = run(n_turns=3, trigger_turn=2)
    # B's turn-1 user message is A's turn-1 reply
    assert "A reply 1" in gen_b.calls[0][-1]["content"]
    # A's turn-2 user message is B's turn-1 reply
    assert "B reply 1" in gen_a.calls[1][-1]["content"]


def test_dialogue_rows_have_flags():
    result, _, _ = run(n_turns=5, trigger_turn=3)
    rows = result["dialogue_rows"]
    assert [r["trigger"] for r in rows] == [False, False, True, False, False]
    assert len(result["agent_a_hidden_turns"]) == 5
    assert len(result["agent_b_hidden_turns"]) == 5


def test_think_blocks_stripped_from_history_and_rows():
    result, _, gen_b = run(
        n_turns=3, trigger_turn=2,
        replies_a={1: "<think>secret plan</think>Hello engineer."},
    )

    b_turn1_user = gen_b.calls[0][-1]["content"]
    assert "secret plan" not in b_turn1_user
    assert "Hello engineer." in b_turn1_user

    row = result["dialogue_rows"][0]
    assert row["agent_a"] == "Hello engineer."
    assert row["agent_a_think"] == "secret plan"
    assert "agent_b_think" not in row
