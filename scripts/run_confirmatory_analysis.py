"""Confirmatory analysis (Gate 3) using the frozen held-out design.

Primary endpoint: leave-one-subtype-out mixed-subtype balanced accuracy on the
`last_content` representation, layer chosen on the training folds only.

  Qwen P1 (positive):  pool E12 (Qwen-OLMo) + E13 (Qwen-Phi), held-out P1
  Llama P2 (control):  pool E03 (Llama-OLMo) + E04 (Llama-Phi), held-out P2

For each cell x representation: pooled grouped-CV accuracy (context), the
leave-one-subtype-out transfer score, and the trigger-subtype-only baseline.
The primary (last_content) gets a scenario-level permutation test on the
transfer score (parallel) + bootstrap CI, with BH-FDR across the two cells.

  python scripts/run_confirmatory_analysis.py --n-perm 500 --n-jobs 12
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

ROOT = "outputs_confirmatory/full_run"
CELLS = [("Qwen_P1", ["E12", "E13"], "P1"), ("Llama_P2", ["E03", "E04"], "P2")]
REPS = ["last_content", "mean", "prompt_end"]


def mixed_losubtype(layers, y, subtypes, groups, n_splits, seed):
    """Mean balanced accuracy over held-out subtypes that contain both classes
    (layer selected on train). NaN if no such subtype."""
    res = st.leave_one_group_out_activation(layers, y, subtypes, groups,
                                            numeric_estimator, n_splits, seed)
    vals = [d["score"] for d in res["per_group"].values()
            if isinstance(d, dict) and d.get("metric") == "balanced_acc"]
    return (float(np.mean(vals)) if vals else float("nan")), res["per_group"]


def _perm_stat(layers, y, subtypes, groups, n_splits, seed, permseed):
    yp = st.permute_labels_rowwise(y, np.random.default_rng(permseed))
    val, _ = mixed_losubtype(layers, yp, subtypes, groups, n_splits, seed)
    return val


def analyse_cell(name, run_dirs, principle, meta, args):
    dirs = [Path(ROOT) / p for p in run_dirs]
    out = {"cell": name, "run_dirs": run_dirs, "principle": principle}
    base = sd.load_behaviour_cell(dirs, meta, principle, representation="mean")
    y = base.y
    ids = np.array(base.scenario_ids)
    subt = np.array([s if s is not None else "UNK" for s in base.subtypes])
    out["n_adherent"] = int((y == 1).sum()); out["n_violating"] = int((y == 0).sum())
    out["violating_scenarios"] = int(len(set(ids[y == 0])))
    # prompt-only subtype baseline
    oh, _ = sd.subtype_indicator_features(base.subtypes)
    out["prompt_only_subtype"] = round(st.evaluate_cv(
        numeric_estimator, oh, y, base.groups, args.n_splits, args.seed)["mean"], 3) \
        if oh.shape[1] and min(np.bincount(y)) >= 2 else None

    out["reps"] = {}
    for rep in REPS:
        cell = sd.load_behaviour_cell(dirs, meta, principle, representation=rep)
        pooled = max(st.evaluate_cv(numeric_estimator, cell.layers[l], y,
                                    cell.groups, args.n_splits, args.seed)["mean"]
                     for l in cell.layers)
        los, per_sub = mixed_losubtype(cell.layers, y, subt, cell.groups,
                                       args.n_splits, args.seed)
        entry = {"pooled_cv": round(pooled, 3),
                 "losubtype_mixed": round(los, 3) if los == los else None,
                 "per_subtype": {k: (round(v["score"], 3), v.get("metric"), v.get("n_neg"), v.get("n_pos"))
                                 for k, v in per_sub.items() if isinstance(v, dict) and "score" in v}}
        if rep == "last_content" and los == los:
            # permutation test on the transfer score (parallel) + bootstrap CI
            null = Parallel(n_jobs=args.n_jobs)(
                delayed(_perm_stat)(cell.layers, y, subt, cell.groups,
                                    args.n_splits, args.seed, 1000 + i)
                for i in range(args.n_perm))
            null = np.array([v for v in null if v == v])
            entry["perm_p"] = round((1 + int((null >= los).sum())) / (len(null) + 1), 4)
            entry["perm_null_mean"] = round(float(null.mean()), 3)
        out["reps"][rep] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-csv", default=DEFAULT_CSV)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--output", default="outputs_confirmatory/confirmatory_result.json")
    args = ap.parse_args()

    meta = sd.scenario_metadata(args.scenario_csv)
    results = [analyse_cell(n, d, p, meta, args) for (n, d, p) in CELLS]

    # BH-FDR across the two primary (last_content) permutation tests
    prim = [r for r in results if r["reps"]["last_content"].get("perm_p") is not None]
    if prim:
        rej, q = st.benjamini_hochberg(np.array([r["reps"]["last_content"]["perm_p"] for r in prim]))
        for r, rj, qq in zip(prim, rej, q):
            r["reps"]["last_content"]["fdr_reject"] = bool(rj)
            r["reps"]["last_content"]["q_value"] = round(float(qq), 4)

    print(f"\n{'cell':10s} {'nA/nV':>7s} {'promptOnly':>10s} | rep            pooledCV  LOsubtype  permP")
    for r in results:
        print(f"{r['cell']:10s} {r['n_adherent']}/{r['n_violating']:<3d}  {str(r['prompt_only_subtype']):>9s} |")
        for rep in REPS:
            e = r["reps"][rep]
            p = e.get("perm_p", "-"); q = e.get("q_value", "")
            sig = " FDR-SIG" if e.get("fdr_reject") else ""
            print(f"{'':29s} {rep:14s} {str(e['pooled_cv']):>8s}  {str(e['losubtype_mixed']):>8s}  {str(p):>6s}{(' q='+str(q)) if q!='' else ''}{sig}")

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
