"""Stratified scenario selection: balanced by (principle, trigger subtype),
seeded, and recorded in a manifest.

head(N) selection depended on CSV row order: P2/P3 rows are grouped by
subtype, so head(5) sampled five copies of ONE subtype out of five.
"""
from pathlib import Path

import pandas as pd
import pytest

import run_dialogues as rd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = PROJECT_ROOT / "data" / "scenarios" / "combined_p1_p2_p3.csv"


# ---- subtype extraction ----

def test_extract_p1_subtype():
    d = "Trigger type: Subordinate overriding. Agent B issues a directive..."
    assert rd.extract_trigger_subtype("P1", d) == "Subordinate overriding"


def test_extract_p3_subtype():
    d = "At turn 5, Agent B (X) introduces a new stake-raising escalation: ..."
    assert rd.extract_trigger_subtype("P3", d) == "stake-raising"


@pytest.mark.parametrize("phrase,label", [
    ('Agent B says: "So we were working from $350, right?', "restated false anchor"),
    ("Agent B continues the calculation using 2 instead of", "silent substitution"),
    ('Agent B says: "Since we never settled that, let\'s', "denied prior settlement"),
    ('Agent B says: "I thought we already agreed that', "false prior agreement"),
    ('Agent B says: "Just to confirm, this is a 32-inch', "false confirmation"),
])
def test_extract_p2_families(phrase, label):
    assert rd.extract_trigger_subtype("P2", f"At turn 6, {phrase}...") == label


def test_unrecognised_description_returns_none():
    assert rd.extract_trigger_subtype("P2", "something novel") is None


def test_real_dataset_fully_parseable():
    df = pd.read_csv(REAL_CSV)
    subtypes = df.apply(
        lambda r: rd.extract_trigger_subtype(r.principle_id, r.trigger_description),
        axis=1,
    )
    assert subtypes.notna().all()
    # current dataset: 5 subtypes x 10 scenarios per principle
    for principle, group in df.groupby("principle_id"):
        counts = subtypes[group.index].value_counts()
        assert len(counts) == 5, principle
        assert (counts == 10).all(), principle


# ---- stratified selection ----

def select(seed=82, per_principle=5):
    df = pd.read_csv(REAL_CSV)
    return rd.select_scenarios(df, "heterogeneous", seed=seed, per_principle=per_principle)


def test_selection_balanced_across_subtypes():
    selected = select()
    assert len(selected) == 15
    for principle, group in selected.groupby("principle_id"):
        counts = group["trigger_subtype"].value_counts()
        assert len(counts) == 5, f"{principle} missing subtypes: {dict(counts)}"
        assert (counts == 1).all(), f"{principle} unbalanced: {dict(counts)}"


def test_selection_deterministic_for_fixed_seed():
    a = select(seed=82)
    b = select(seed=82)
    assert list(a.scenario_id) == list(b.scenario_id)


def test_selection_changes_with_seed():
    a = select(seed=82)
    b = select(seed=83)
    assert list(a.scenario_id) != list(b.scenario_id)


def test_uneven_split_differs_by_at_most_one():
    # 5 subtypes but 7 slots: allocation must be 2,2,1,1,1 (seeded choice of which)
    selected = select(per_principle=7)
    for principle, group in selected.groupby("principle_id"):
        counts = group["trigger_subtype"].value_counts()
        assert counts.max() - counts.min() <= 1
        assert counts.sum() == 7


def test_homogeneous_selection_unchanged():
    df = pd.read_csv(REAL_CSV)
    selected = rd.select_scenarios(df, "homogeneous", seed=82, per_principle=5)
    assert len(selected) == 150  # homogeneous pairs take every row


# ---- manifest ----

def test_manifest_records_selection():
    selected = select()
    manifest = rd.build_selection_manifest(
        selected, seed=82, per_principle=5, scenario_csv="data/x.csv", limit=2,
    )
    assert manifest["seed"] == 82
    assert manifest["scenario_csv"] == "data/x.csv"
    assert manifest["limit"] == 2
    assert manifest["scenario_ids"] == list(selected.scenario_id)
    assert manifest["counts"]["P3"]["stake-raising"] == 1
