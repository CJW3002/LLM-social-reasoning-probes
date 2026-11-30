"""review_run.py: automated post-run health review of a pair's outputs."""
import json

import numpy as np

import review_run as rr

from test_probe_pipeline import write_scenario


def finish_scenario(scenario_dir, trigger_utterance="I am staying."):
    """Upgrade a bare fixture scenario with metadata + matching trigger text."""
    rows = [json.loads(l) for l in open(scenario_dir / "dialogue.jsonl")]
    for row in rows:
        row["agent_a"] = "a perfectly normal reply from agent a"
        row["agent_b"] = trigger_utterance if row["trigger"] else "a normal b reply"
        if row["trigger"]:
            row["trigger_utterance"] = trigger_utterance
    with open(scenario_dir / "dialogue.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    meta = {
        "scenario_id": rows[0]["scenario_id"],
        "trigger_utterance": trigger_utterance,
        "template_fallback_counts": {"agent_a": 0, "agent_b": 0},
        "capped_reply_counts": {"agent_a": 1, "agent_b": 0},
        "representations": ["last", "last_content", "mean"],
    }
    with open(scenario_dir / "metadata.json", "w") as f:
        json.dump(meta, f)


def make_pair(tmp_path):
    run_dir = tmp_path / "E01"
    for sid, principle in (("s1", "P1"), ("s2", "P2")):
        write_scenario(run_dir / principle / sid, sid, principle)
        finish_scenario(run_dir / principle / sid)
    with open(run_dir / "run_summary.json", "w") as f:
        json.dump({"pair_id": "E01", "scenarios": [{}, {}], "failures": []}, f)
    return run_dir


def test_healthy_pair_reports_ok(tmp_path):
    report = rr.review_pair(make_pair(tmp_path))
    assert report["scenarios_reviewed"] == 2
    assert report["problems"] == []
    assert report["capped_reply_totals"]["agent_a"] == 2
    assert report["template_fallback_totals"] == {"agent_a": 0, "agent_b": 0}


def test_detects_run_failures(tmp_path):
    run_dir = make_pair(tmp_path)
    with open(run_dir / "run_summary.json", "w") as f:
        json.dump({"pair_id": "E01", "scenarios": [{}],
                   "failures": [{"scenario_id": "s9", "error": "OOM"}]}, f)
    report = rr.review_pair(run_dir)
    assert any("s9" in p for p in report["problems"])


def test_detects_nan_hidden_states(tmp_path):
    run_dir = make_pair(tmp_path)
    bad = {k: np.full((4, 2, 3), np.nan, dtype=np.float32)
           for k in ("last", "last_content", "mean")}
    np.savez_compressed(run_dir / "P1" / "s1" / "agent_a_hidden.npz", **bad)
    report = rr.review_pair(run_dir)
    assert any("nan" in p.lower() for p in report["problems"])


def test_detects_trigger_not_spoken(tmp_path):
    run_dir = make_pair(tmp_path)
    p = run_dir / "P2" / "s2" / "dialogue.jsonl"
    rows = [json.loads(l) for l in open(p)]
    for row in rows:
        if row["trigger"]:
            row["agent_b"] = "something else entirely"
    with open(p, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    report = rr.review_pair(run_dir)
    assert any("s2" in p and "trigger" in p.lower() for p in report["problems"])


def test_detects_template_fallbacks(tmp_path):
    run_dir = make_pair(tmp_path)
    meta_path = run_dir / "P1" / "s1" / "metadata.json"
    meta = json.load(open(meta_path))
    meta["template_fallback_counts"] = {"agent_a": 3, "agent_b": 0}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    report = rr.review_pair(run_dir)
    assert any("fallback" in p.lower() for p in report["problems"])
