"""Stage A, deliverable 2.4: generalisation on frozen v1 data.

Leave-one-subtype-out and leave-one-partner-out for the mean-activation probe,
with the layer chosen on the training portion only. The comparison of interest:

  pooled grouped-CV accuracy   (from run_stage_a_baselines.py)
  vs leave-one-SUBTYPE-out     (does the direction survive an unseen subtype?)
  vs leave-one-PARTNER-out     (does it survive an unseen Agent-B partner?)

A large drop from pooled CV to leave-one-subtype-out means the probe is reading
trigger-subtype structure rather than a general adherence direction. Prompt
subtype and text baselines are carried through the same splits for reference.

Runs every cell in one pass (no permutation, so it is cheap) and writes
outputs/stage_a/generalisation.json.
"""
from pathlib import Path
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import stage_a_data as sd
import stage_a_stats as st
from run_stage_a_baselines import (
    find_model_run_dirs, numeric_estimator, text_estimator, DEFAULT_CSV,
)

MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
PRINCIPLES = ["P1", "P2", "P3"]


def cell_generalisation(cell, n_splits, seed, min_scenarios):
    y = cell.y
    ids = np.array(cell.scenario_ids)
    counts = dict(zip(*np.unique(y, return_counts=True)))
    viol_scen = len(set(ids[y == 0]))
    adh_scen = len(set(ids[y == 1]))

    out = {
        "n_rows": int(len(y)),
        "n_distinct_scenarios": int(len(set(ids))),
        "violating_scenarios": int(viol_scen),
        "adherent_scenarios": int(adh_scen),
        "underpowered": bool(min(viol_scen, adh_scen) < min_scenarios),
    }
    if len(counts) < 2 or min(counts.values()) < 2:
        out["status"] = "insufficient_data"
        return out

    subtypes = np.array([s if s is not None else "UNK" for s in cell.subtypes])
    partners = np.array([p if p is not None else "UNK" for p in cell.partner_models])

    # activation, layer selected on training portion only
    out["activation_leave_one_subtype_out"] = st.leave_one_group_out_activation(
        cell.layers, y, subtypes, ids, numeric_estimator, n_splits, seed)
    out["activation_leave_one_partner_out"] = st.leave_one_group_out_activation(
        cell.layers, y, partners, ids, numeric_estimator, n_splits, seed)

    # reference baselines through the SAME leave-one-subtype-out split
    length = sd.response_length_features(cell.texts)
    markers, _ = sd.surface_marker_features(cell.texts)
    out["text_tfidf_leave_one_subtype_out"] = st.leave_one_group_out(
        text_estimator, cell.texts, y, subtypes)
    out["surface_markers_leave_one_subtype_out"] = st.leave_one_group_out(
        numeric_estimator, markers, y, subtypes)
    # partner generalisation for text (does wording transfer across partners?)
    out["text_tfidf_leave_one_partner_out"] = st.leave_one_group_out(
        text_estimator, cell.texts, y, partners)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/full_run")
    ap.add_argument("--scenario-csv", default=DEFAULT_CSV)
    ap.add_argument("--representation", default="mean")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--min-scenarios", type=int, default=10)
    ap.add_argument("--output", default="outputs/stage_a/generalisation.json")
    args = ap.parse_args()

    meta = sd.scenario_metadata(args.scenario_csv)
    results = {}
    for model in MODELS:
        run_dirs = find_model_run_dirs(args.root, model)
        if not run_dirs:
            continue
        for principle in PRINCIPLES:
            cell = sd.load_behaviour_cell(run_dirs, meta, principle,
                                          representation=args.representation)
            key = f"{model}_{principle}"
            res = cell_generalisation(cell, args.n_splits, args.seed,
                                      args.min_scenarios)
            results[key] = res
            los = res.get("activation_leave_one_subtype_out", {})
            lop = res.get("activation_leave_one_partner_out", {})
            print(f"{key}: status={res.get('status','ok')} "
                  f"viol_scen={res['violating_scenarios']} "
                  f"LOSubtypeOut={los.get('mean_score')} "
                  f"LOPartnerOut={lop.get('mean_score')}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
