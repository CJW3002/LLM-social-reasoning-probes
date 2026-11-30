"""Fix 5: output files must appear atomically (no partial files for --resume)."""
import json

import numpy as np
import pytest

import run_dialogues as rd


def no_tmp_files(directory):
    return not [p for p in directory.iterdir() if ".tmp" in p.name]


def test_atomic_write_json_success(tmp_path):
    path = tmp_path / "metadata.json"
    rd.atomic_write_json(path, {"status": "ok"})

    with open(path) as f:
        assert json.load(f) == {"status": "ok"}
    assert no_tmp_files(tmp_path)


def test_atomic_write_json_failure_leaves_no_file(tmp_path):
    path = tmp_path / "metadata.json"

    with pytest.raises(TypeError):
        rd.atomic_write_json(path, {"bad": object()})

    assert not path.exists()
    assert no_tmp_files(tmp_path)


def test_atomic_write_json_failure_preserves_existing_file(tmp_path):
    path = tmp_path / "metadata.json"
    rd.atomic_write_json(path, {"version": 1})

    with pytest.raises(TypeError):
        rd.atomic_write_json(path, {"bad": object()})

    with open(path) as f:
        assert json.load(f) == {"version": 1}


def test_atomic_write_jsonl_success(tmp_path):
    path = tmp_path / "dialogue.jsonl"
    rows = [{"turn": 1}, {"turn": 2}]
    rd.atomic_write_jsonl(path, rows)

    with open(path) as f:
        assert [json.loads(line) for line in f] == rows
    assert no_tmp_files(tmp_path)


def test_atomic_savez_success(tmp_path):
    path = tmp_path / "agent_a_hidden.npz"
    hidden = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    rd.atomic_savez(path, hidden=hidden)

    np.testing.assert_array_equal(np.load(path)["hidden"], hidden)
    assert no_tmp_files(tmp_path)


def test_atomic_savez_failure_leaves_no_file(tmp_path, monkeypatch):
    path = tmp_path / "agent_a_hidden.npz"

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(rd.np, "savez_compressed", boom)

    with pytest.raises(OSError):
        rd.atomic_savez(path, hidden=np.zeros(3))

    assert not path.exists()
    assert no_tmp_files(tmp_path)
