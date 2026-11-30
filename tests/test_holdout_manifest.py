"""Held-out scenario partitioning for the confirmatory pipeline.

v1 used a fixed seeded selection (dev). The confirmatory work must run on
scenarios that were never in v1, split further into a canary subset and a frozen
test set. The integrity properties that protect pre-registration: dev exactly
equals the v1 selection, and dev / canary / test never overlap.
"""
import pandas as pd
import pytest

import run_dialogues as rd
import holdout_manifest as hm

CSV = "data/scenarios/combined_p1_p2_p3.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV)


def test_stratified_sample_ids_reproduces_select_scenarios(df):
    # refactor guard: the extracted sampler must reproduce v1 selection exactly
    annotated = hm.annotate_subtypes(df)
    ids = set(rd.stratified_sample_ids(annotated, seed=82, per_principle=15))
    v1 = set(rd.select_scenarios(df, "heterogeneous", seed=82, per_principle=15)["scenario_id"])
    assert ids == v1
    assert len(ids) == 45


def test_dev_equals_v1_selection(df):
    part = hm.partition_scenarios(df)
    dev = set(part["dev"]["P1"]) | set(part["dev"]["P2"]) | set(part["dev"]["P3"])
    v1 = set(rd.select_scenarios(df, "heterogeneous", seed=82, per_principle=15)["scenario_id"])
    assert dev == v1


def test_partition_is_disjoint(df):
    part = hm.partition_scenarios(df, canary_per_principle=10, principles=("P1", "P2"))
    for p in ("P1", "P2"):
        dev = set(part["dev"][p])
        canary = set(part["canary"][p])
        test = set(part["test"][p])
        assert dev.isdisjoint(canary)
        assert dev.isdisjoint(test)
        assert canary.isdisjoint(test)


def test_partition_covers_all_rows_for_confirmatory_principles(df):
    part = hm.partition_scenarios(df, canary_per_principle=10, principles=("P1", "P2"))
    for p in ("P1", "P2"):
        total = set(df[df["principle_id"] == p]["scenario_id"])
        union = set(part["dev"][p]) | set(part["canary"][p]) | set(part["test"][p])
        assert union == total


def test_canary_size_matches_request(df):
    part = hm.partition_scenarios(df, canary_per_principle=10, principles=("P1", "P2"))
    for p in ("P1", "P2"):
        assert len(part["canary"][p]) == 10


def test_canary_is_subtype_balanced(df):
    part = hm.partition_scenarios(df, canary_per_principle=10, principles=("P1", "P2"))
    annotated = hm.annotate_subtypes(df)
    for p in ("P1", "P2"):
        sub = annotated[annotated["scenario_id"].isin(part["canary"][p])]["trigger_subtype"]
        counts = sub.value_counts()
        # 10 over 5 subtypes, balanced -> counts differ by at most one
        assert counts.max() - counts.min() <= 1


def test_partition_is_deterministic(df):
    a = hm.partition_scenarios(df, canary_per_principle=10)
    b = hm.partition_scenarios(df, canary_per_principle=10)
    assert a == b
