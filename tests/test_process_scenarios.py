"""Fix 6: one failing scenario must not abort the whole run."""
import numpy as np
import pandas as pd

import run_dialogues as rd


def make_selected():
    return pd.DataFrame([
        {"scenario_id": "P1_001", "principle_id": "P1", "trigger_turn": 3},
        {"scenario_id": "P1_002", "principle_id": "P1", "trigger_turn": 3},
        {"scenario_id": "P1_003", "principle_id": "P1", "trigger_turn": 3},
    ])


def test_failure_is_recorded_and_run_continues(tmp_path):
    ran = []

    def run_one(scenario):
        if scenario["scenario_id"] == "P1_002":
            raise RuntimeError("CUDA out of memory")
        ran.append(scenario["scenario_id"])
        return {"scenario_id": scenario["scenario_id"]}

    run_metadata, failures = rd.process_scenarios(
        selected=make_selected(),
        run_one=run_one,
        resume=False,
        output_root=tmp_path,
        backend_name="mock_run",
        pair_id="E01",
    )

    assert ran == ["P1_001", "P1_003"]
    assert [m["scenario_id"] for m in run_metadata] == ["P1_001", "P1_003"]
    assert len(failures) == 1
    assert failures[0]["scenario_id"] == "P1_002"
    assert "CUDA out of memory" in failures[0]["error"]


def test_resume_skips_complete_scenarios(tmp_path):
    selected = make_selected()

    # make P1_001 look complete on disk
    scenario = selected.iloc[0]
    out_dir = rd.scenario_output_dir(tmp_path, "mock_run", "E01", scenario)
    out_dir.mkdir(parents=True)
    rd.atomic_savez(out_dir / "agent_a_hidden.npz", hidden=np.zeros(3))
    rd.atomic_savez(out_dir / "agent_b_hidden.npz", hidden=np.zeros(3))
    rd.atomic_write_jsonl(out_dir / "dialogue.jsonl", [{"turn": 1}])
    rd.atomic_write_json(out_dir / "metadata.json", {
        "scenario_id": "P1_001",
        "activation_schema_version": rd.ACTIVATION_SCHEMA_VERSION,
    })

    ran = []

    def run_one(scenario):
        ran.append(scenario["scenario_id"])
        return {"scenario_id": scenario["scenario_id"]}

    run_metadata, failures = rd.process_scenarios(
        selected=selected,
        run_one=run_one,
        resume=True,
        output_root=tmp_path,
        backend_name="mock_run",
        pair_id="E01",
    )

    assert ran == ["P1_002", "P1_003"]
    assert len(run_metadata) == 3  # skipped scenario still contributes metadata
    assert failures == []
