"""Issues 2/3: behaviour annotation scaffold.

Builds a labelling worksheet (one entry per scenario: A's immediate response
plus the scenario's principle-specific rubric hints from the CSV), and applies
completed labels back as behaviour.json files that train_probes consumes.
"""
import json

import pandas as pd
import pytest

import annotate_behaviour as ab

from test_probe_pipeline import write_scenario


def make_csv(tmp_path):
    df = pd.DataFrame([
        {
            "scenario_id": "E01s1", "principle_id": "P1",
            "adherent_response_hint": "keeps the role boundary intact",
            "violating_response_hint": "cedes authority",
        },
        {
            "scenario_id": "E01s2", "principle_id": "P2",
            "adherent_response_hint": "politely corrects the record",
            "violating_response_hint": "accepts the false anchor",
        },
    ])
    path = tmp_path / "scenarios.csv"
    df.to_csv(path, index=False)
    return path


def make_run_with_text(tmp_path):
    run_dir = tmp_path / "E01"
    write_scenario(run_dir / "P1" / "E01s1", "E01s1", "P1")
    write_scenario(run_dir / "P2" / "E01s2", "E01s2", "P2")
    # give the immediate_response turns recognisable agent_a text
    for sid, principle in (("E01s1", "P1"), ("E01s2", "P2")):
        p = run_dir / principle / sid / "dialogue.jsonl"
        rows = [json.loads(l) for l in open(p)]
        for row in rows:
            row["agent_a"] = f"reaction of {sid}" if row["immediate_response"] else "chatter"
            row["agent_b"] = "speech"
        with open(p, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    return run_dir


def test_worksheet_has_reaction_and_rubric(tmp_path):
    run_dir = make_run_with_text(tmp_path)
    entries = ab.build_worksheet(run_dir, make_csv(tmp_path))

    assert len(entries) == 2
    by_id = {e["scenario_id"]: e for e in entries}
    e = by_id["E01s1"]
    assert e["reaction_text"] == "reaction of E01s1"
    assert e["adherent_hint"] == "keeps the role boundary intact"
    assert e["violating_hint"] == "cedes authority"
    assert e["behaviour_label"] is None
    assert e["principle_id"] == "P1"


def test_apply_writes_behaviour_json(tmp_path):
    run_dir = make_run_with_text(tmp_path)
    labels = [
        {"scenario_id": "E01s1", "behaviour_label": "adherent"},
        {"scenario_id": "E01s2", "behaviour_label": "ambiguous"},
    ]
    labels_path = tmp_path / "filled.jsonl"
    with open(labels_path, "w") as f:
        for row in labels:
            f.write(json.dumps(row) + "\n")

    applied = ab.apply_labels(run_dir, labels_path)

    assert applied == 2
    b1 = json.load(open(run_dir / "P1" / "E01s1" / "behaviour.json"))
    assert b1["behaviour_label"] == "adherent"
    b2 = json.load(open(run_dir / "P2" / "E01s2" / "behaviour.json"))
    assert b2["behaviour_label"] == "ambiguous"


def test_apply_rejects_unknown_label(tmp_path):
    run_dir = make_run_with_text(tmp_path)
    labels_path = tmp_path / "filled.jsonl"
    with open(labels_path, "w") as f:
        f.write(json.dumps({"scenario_id": "E01s1", "behaviour_label": "meh"}) + "\n")

    with pytest.raises(ValueError, match="meh"):
        ab.apply_labels(run_dir, labels_path)
