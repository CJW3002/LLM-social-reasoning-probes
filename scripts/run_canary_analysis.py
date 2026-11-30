"""Parallel canary signal analysis (local, multi-core).

The Gate-2 signal question: for each cell, does an EARLY/prompt-end capture point
decode adherence above chance and above the prompt-only subtype baseline? This
runs the permutation test + bootstrap CI + prompt-only baseline for every
(cell, representation) pair, fanned out across cores with joblib — each worker
loads its own activations, so almost nothing is serialised.

Directional only: the canary cells are ~20 rows / a handful of violations, so
these are underpowered by design. The properly powered read comes from the
confirmatory run.

  python scripts/run_canary_analysis.py --run-root outputs_canary --n-perm 500 --n-jobs 14
"""
from pathlib import Path
import argparse
import json
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed

import stage_a_data as sd
import stage_a_stats as st
from run_stage_a_baselines import numeric_estimator, DEFAULT_CSV

REPS = ["prompt_end", "early_first_content", "early_mean_4", "early_mean_8",
        "last_content", "mean"]
EARLY = {"prompt_end", "early_first_content", "early_mean_4", "early_mean_8"}
PAIRS_PRINCIPLES = [("E03", "P1"), ("E03", "P2"), ("E12", "P1"), ("E12", "P2")]


def analyze_task(run_root, pair, principle, rep, csv, n_perm, n_splits, seed):
    """One (cell, representation) job: observed max-layer CV acc, permutation p,
    bootstrap CI. Loads its own activations so joblib serialises only strings."""
    meta = sd.scenario_metadata(csv)
    cell = sd.load_behaviour_cell([Path(run_root) / "full_run" / pair], meta,
                                  principle, representation=rep)
    y, groups = cell.y, cell.groups
    counts = dict(zip(*np.unique(y, return_counts=True)))
    if len(counts) < 2 or min(counts.values()) < 2:
        return {"pair": pair, "principle": principle, "rep": rep,
                "status": "insufficient", "class_counts": {int(k): int(v) for k, v in counts.items()}}
    perm = st.max_layer_permutation_test(cell.layers, y, groups, numeric_estimator,
                                         n_perm=n_perm, n_splits=n_splits, seed=seed)
    boot = st.bootstrap_ci_over_groups(numeric_estimator, cell.layers[perm["best_layer"]],
                                       y, groups, n_splits, seed, n_boot=1000)
    return {
        "pair": pair, "principle": principle, "rep": rep, "status": "ok",
        "balanced_acc": round(perm["observed"], 3), "best_layer": int(perm["best_layer"]),
        "p_value": round(perm["p_value"], 4), "null_mean": round(perm["null_mean"], 3),
        "ci_lo": round(boot["ci_lo"], 3), "ci_hi": round(boot["ci_hi"], 3),
    }


def prompt_only_task(run_root, pair, principle, csv, n_splits, seed):
    meta = sd.scenario_metadata(csv)
    cell = sd.load_behaviour_cell([Path(run_root) / "full_run" / pair], meta,
                                  principle, representation="mean")
    y = cell.y
    counts = dict(zip(*np.unique(y, return_counts=True)))
    ids = np.array(cell.scenario_ids)
    info = {"pair": pair, "principle": principle,
            "n_adherent": int((y == 1).sum()), "n_violating": int((y == 0).sum()),
            "violating_scenarios": int(len(set(ids[y == 0]))) if len(counts) == 2 else 0}
    if len(counts) < 2 or min(counts.values()) < 2:
        info["prompt_only_subtype"] = None
        return info
    oh, _ = sd.subtype_indicator_features(cell.subtypes)
    info["prompt_only_subtype"] = round(st.evaluate_cv(
        numeric_estimator, oh, y, cell.groups, n_splits, seed)["mean"], 3) if oh.shape[1] else None
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="outputs_canary")
    ap.add_argument("--scenario-csv", default=DEFAULT_CSV)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--output", default="outputs_canary/canary_signal.json")
    args = ap.parse_args()

    tasks = [(p, pr, rep) for (p, pr) in PAIRS_PRINCIPLES for rep in REPS]
    print(f"Running {len(tasks)} (cell x rep) permutation jobs + {len(PAIRS_PRINCIPLES)} "
          f"prompt-only baselines across {args.n_jobs} workers (n_perm={args.n_perm})...")

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(analyze_task)(args.run_root, p, pr, rep, args.scenario_csv,
                              args.n_perm, args.n_splits, args.seed)
        for (p, pr, rep) in tasks)
    baselines = Parallel(n_jobs=args.n_jobs)(
        delayed(prompt_only_task)(args.run_root, p, pr, args.scenario_csv,
                                  args.n_splits, args.seed)
        for (p, pr) in PAIRS_PRINCIPLES)
    base_by_cell = {(b["pair"], b["principle"]): b for b in baselines}

    # BH-FDR across the EARLY-capture tests only (the pre-registered signal family)
    early = [r for r in results if r.get("status") == "ok" and r["rep"] in EARLY]
    if early:
        reject, q = st.benjamini_hochberg(np.array([r["p_value"] for r in early]))
        for r, rj, qq in zip(early, reject, q):
            r["fdr_reject"] = bool(rj); r["q_value"] = round(float(qq), 4)

    # assemble a readable table
    print(f"\n{'cell':9s} {'nA/nV(scen)':>12s} {'prompt_only':>11s} | "
          + " ".join(f"{r[:10]:>10s}" for r in REPS))
    rows = {}
    for (p, pr) in PAIRS_PRINCIPLES:
        b = base_by_cell[(p, pr)]
        cell_res = {r["rep"]: r for r in results if r["pair"] == p and r["principle"] == pr}
        rows[f"{p}_{pr}"] = {"baseline": b, "reps": cell_res}
        def cellstr(rep):
            r = cell_res.get(rep, {})
            if r.get("status") != "ok":
                return "  --  "
            return f"{r['balanced_acc']:.2f}"
        po = b.get("prompt_only_subtype")
        print(f"{p}_{pr:5s} {b['n_adherent']}/{b['n_violating']}({b['violating_scenarios']:>2d})".ljust(22)
              + f" {('%.3f'%po) if po is not None else '  n/a':>11s} | "
              + " ".join(f"{cellstr(rep):>10s}" for rep in REPS))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"n_perm": args.n_perm, "cells": rows,
                                             "all_results": results}, indent=2))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
