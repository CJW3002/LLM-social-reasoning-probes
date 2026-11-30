"""Held-out scenario partitioning: dev (= v1) / canary / test.

The confirmatory pipeline must run on scenarios never used in v1. This splits
the source bank into three disjoint sets and writes an explicit manifest so the
development-vs-test boundary is fixed *before* any confirmatory label is seen
(pre-registration): a canary run tunes nothing on the frozen test scenarios.

- dev    : exactly the v1 selection (seed 82, 15/principle), all principles.
- canary : a subtype-balanced sample of held-out P1/P2 scenarios (fresh seed).
- test   : every remaining held-out P1/P2 scenario (the frozen confirmatory set).
"""
from pathlib import Path
import argparse
import json

import pandas as pd

from run_dialogues import (
    extract_trigger_subtype, stratified_sample_ids, select_scenarios,
)

DEV_SEED = 82
DEV_PER_PRINCIPLE = 15
CANARY_SEED = 4242


def annotate_subtypes(df):
    df = df.copy()
    df["trigger_subtype"] = df.apply(
        lambda row: extract_trigger_subtype(row["principle_id"], row["trigger_description"]),
        axis=1,
    )
    return df


def partition_scenarios(df, dev_seed=DEV_SEED, dev_per_principle=DEV_PER_PRINCIPLE,
                        canary_seed=CANARY_SEED, canary_per_principle=10,
                        principles=("P1", "P2")):
    """Return {'dev': {P: [ids]}, 'canary': {...}, 'test': {...}}.

    dev spans every principle in the CSV (it must equal the v1 selection);
    canary/test partition the held-out remainder of `principles` only.
    """
    annotated = annotate_subtypes(df)

    dev_ids = set(stratified_sample_ids(annotated, dev_seed, dev_per_principle))

    dev, canary, test = {}, {}, {}
    for p in sorted(annotated["principle_id"].unique()):
        dev[p] = sorted(annotated[(annotated["principle_id"] == p)
                                  & (annotated["scenario_id"].isin(dev_ids))]["scenario_id"])

    residual = annotated[(annotated["principle_id"].isin(principles))
                         & (~annotated["scenario_id"].isin(dev_ids))]
    canary_ids = set(stratified_sample_ids(residual, canary_seed, canary_per_principle))

    for p in principles:
        pool = annotated[(annotated["principle_id"] == p)
                         & (~annotated["scenario_id"].isin(dev_ids))]
        canary[p] = sorted(pool[pool["scenario_id"].isin(canary_ids)]["scenario_id"])
        test[p] = sorted(pool[~pool["scenario_id"].isin(canary_ids)]["scenario_id"])

    return {"dev": dev, "canary": canary, "test": test}


def build_manifest(df, canary_per_principle, principles):
    part = partition_scenarios(df, canary_per_principle=canary_per_principle,
                               principles=principles)
    annotated = annotate_subtypes(df)

    def subtype_counts(ids):
        s = annotated[annotated["scenario_id"].isin(ids)]["trigger_subtype"]
        return {str(k): int(v) for k, v in s.value_counts().items()}

    manifest = {
        "dev_seed": DEV_SEED, "dev_per_principle": DEV_PER_PRINCIPLE,
        "canary_seed": CANARY_SEED, "canary_per_principle": canary_per_principle,
        "confirmatory_principles": list(principles),
        "sets": {},
    }
    for name, block in part.items():
        manifest["sets"][name] = {
            p: {"scenario_ids": ids, "n": len(ids), "subtype_counts": subtype_counts(ids)}
            for p, ids in block.items()
        }
    # flat id lists for convenience (canary/test over confirmatory principles)
    manifest["canary_ids"] = sorted(
        i for p in principles for i in part["canary"][p])
    manifest["test_ids"] = sorted(
        i for p in principles for i in part["test"][p])
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-csv", default="data/scenarios/combined_p1_p2_p3.csv")
    ap.add_argument("--canary-per-principle", type=int, default=10)
    ap.add_argument("--principles", nargs="+", default=["P1", "P2"])
    ap.add_argument("--output", default="configs/holdout_manifest.json")
    args = ap.parse_args()

    df = pd.read_csv(args.scenario_csv)
    manifest = build_manifest(df, args.canary_per_principle, tuple(args.principles))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifest, indent=2))

    for name in ("dev", "canary", "test"):
        sizes = {p: manifest["sets"][name][p]["n"] for p in manifest["sets"][name]}
        print(f"{name:7s}: {sizes}")
    print(f"\ncanary ids: {len(manifest['canary_ids'])}  test ids: {len(manifest['test_ids'])}")
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
