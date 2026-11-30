"""Stage A, deliverables 2.1 + 2.2: text-only and prompt-only baselines vs the
activation probe, on frozen v1 data, using identical scenario groups and folds.

One (Agent-A model, principle) cell per invocation so cells can be fanned out
as independent background processes. For each feature set we report grouped-CV
balanced accuracy, a scenario-level bootstrap CI, and a scenario-level
permutation p-value (max-over-layers for the activation probe, so its
layer-selection is corrected). Out-of-fold predictions are saved.

The fail-fast question (2.1): does the mean-activation probe beat what is
readable from the response wording alone (length, TF-IDF, surface markers)?
The prompt-baseline question (2.2): how much is predictable from trigger
subtype / partner / context length before any activation is used?

Usage:
  python scripts/run_stage_a_baselines.py --model M1 --principle P1 \
      --n-perm 500 --n-boot 1000 [--layer-stride 1]
"""
from pathlib import Path
import argparse
import json
import os
import time

# keep each cell single-threaded so parallel cells don't oversubscribe cores.
# macOS numpy uses Accelerate/vecLib, which honours VECLIB_MAXIMUM_THREADS, NOT
# the OMP/OPENBLAS/MKL vars — set all so this works on both macOS and Linux.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import stage_a_data as sd
import stage_a_stats as st

DEFAULT_CSV = "data/scenarios/combined_p1_p2_p3.csv"


def numeric_estimator():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))


def text_estimator():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000,
                        sublinear_tf=True),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
    )


def find_model_run_dirs(root, model):
    """All pair dirs under root whose Agent A is `model`, by reading one row."""
    root = Path(root)
    out = []
    for pair_dir in sorted(p for p in root.glob("E*") if p.is_dir()):
        rows_file = next(pair_dir.rglob("dialogue.jsonl"), None)
        if rows_file is None:
            continue
        with open(rows_file) as f:
            first = json.loads(f.readline())
        if first.get("agent_a_model") == model:
            out.append(pair_dir)
    return out


def evaluate_feature_set(name, kind, layers_or_X, y, groups, args):
    """kind: 'activation' (dict layer->X, max-over-layers perm) or
    'single' (one X, numeric or text)."""
    est = text_estimator if name == "text_tfidf" else numeric_estimator

    if kind == "activation":
        layers = layers_or_X
        if args.layer_stride > 1:
            keep = sorted(layers)[:: args.layer_stride]
            layers = {l: layers[l] for l in keep}
        perm = st.max_layer_permutation_test(
            layers, y, groups, est,
            n_perm=args.n_perm, n_splits=args.n_splits, seed=args.seed)
        best_layer = perm["best_layer"]
        # full per-layer curve (cheap: no permutation)
        curve = {int(l): st.evaluate_cv(est, layers[l], y, groups,
                                        args.n_splits, args.seed)["mean"]
                 for l in sorted(layers)}
        boot = st.bootstrap_ci_over_groups(
            est, layers[best_layer], y, groups,
            args.n_splits, args.seed, n_boot=args.n_boot)
        return {
            "name": name, "kind": kind,
            "balanced_acc": perm["observed"], "best_layer": int(best_layer),
            "p_value": perm["p_value"], "n_perm": perm["n_perm"],
            "null_mean": perm["null_mean"],
            "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"],
            "layer_curve": curve,
        }

    X = layers_or_X
    ev = st.evaluate_cv(est, X, y, groups, args.n_splits, args.seed)
    perm = st.max_layer_permutation_test(
        {0: X}, y, groups, est,
        n_perm=args.n_perm, n_splits=args.n_splits, seed=args.seed)
    boot = st.bootstrap_ci_over_groups(
        est, X, y, groups, args.n_splits, args.seed, n_boot=args.n_boot)
    return {
        "name": name, "kind": kind,
        "balanced_acc": ev["mean"], "p_value": perm["p_value"],
        "n_perm": perm["n_perm"], "null_mean": perm["null_mean"],
        "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"],
        "oof_pred": ev["oof_pred"].tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Agent-A model id, e.g. M1")
    ap.add_argument("--principle", required=True, choices=["P1", "P2", "P3"])
    ap.add_argument("--root", default="outputs/full_run")
    ap.add_argument("--scenario-csv", default=DEFAULT_CSV)
    ap.add_argument("--representation", default="mean")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--layer-stride", type=int, default=1,
                    help="Subsample layers for the activation permutation null.")
    ap.add_argument("--min-scenarios", type=int, default=10,
                    help="Below this many distinct scenarios in the minority "
                         "class, the cell is flagged underpowered (roadmap rule).")
    ap.add_argument("--output-dir", default="outputs/stage_a/baselines")
    args = ap.parse_args()

    t0 = time.time()
    run_dirs = find_model_run_dirs(args.root, args.model)
    if not run_dirs:
        raise SystemExit(f"No pairs with Agent A = {args.model} under {args.root}")

    meta = sd.scenario_metadata(args.scenario_csv)
    cell = sd.load_behaviour_cell(run_dirs, meta, args.principle,
                                  representation=args.representation)

    y, groups = cell.y, cell.groups
    class_counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    n_rows = len(y)

    # The real unit is the distinct scenario (wording), not the partner-inflated
    # row: the same scenario id appears once per Agent-B partner. Report both.
    ids = np.array(cell.scenario_ids)
    viol_scen = len(set(ids[y == 0]))
    adh_scen = len(set(ids[y == 1]))

    result = {
        "model": args.model, "principle": args.principle,
        "representation": args.representation,
        "run_dirs": [str(r) for r in run_dirs],
        "n_rows": n_rows, "class_counts_rows": class_counts,
        "n_distinct_scenarios": int(len(set(ids))),
        "violating_scenarios": int(viol_scen),
        "adherent_scenarios": int(adh_scen),
        "min_class_rows": int(min(class_counts.values())) if len(class_counts) == 2 else 0,
        "min_class_scenarios": int(min(viol_scen, adh_scen)),
        "skipped": cell.skipped,
        "underpowered": bool(min(viol_scen, adh_scen) < args.min_scenarios),
        "feature_sets": {},
    }

    if len(class_counts) < 2 or min(class_counts.values()) < 2:
        result["status"] = "insufficient_data"
        _save(args, result, t0)
        return

    # feature sets
    length = sd.response_length_features(cell.texts)
    markers, marker_names = sd.surface_marker_features(cell.texts)
    subtype_oh, subtype_cats = sd.subtype_indicator_features(cell.subtypes)
    partner_oh, partner_cats = sd.partner_indicator_features(cell.partner_models)
    prompt_struct = np.column_stack([
        cell.turns.astype(float),
        cell.history_words.astype(float),
        subtype_oh, partner_oh,
    ])

    specs = [
        ("activation_mean", "activation", cell.layers),          # 2.x reference
        ("response_length", "single", length),                   # 2.1
        ("surface_markers", "single", markers),                  # 2.1
        ("text_tfidf", "single", cell.texts),                    # 2.1
        ("prompt_subtype", "single", subtype_oh),                # 2.2
        ("prompt_structured", "single", prompt_struct),          # 2.2
    ]
    for name, kind, X in specs:
        if kind == "single" and np.ndim(X) == 2 and X.shape[1] == 0:
            continue
        result["feature_sets"][name] = evaluate_feature_set(
            name, kind, X, y, groups, args)
        acc = result["feature_sets"][name]["balanced_acc"]
        p = result["feature_sets"][name]["p_value"]
        print(f"  {name:20s} acc={acc:.3f}  p={p:.4f}")

    # headline: does the activation probe beat the best observable baseline?
    act = result["feature_sets"]["activation_mean"]["balanced_acc"]
    baselines = {k: v["balanced_acc"] for k, v in result["feature_sets"].items()
                 if k != "activation_mean"}
    best_base_name = max(baselines, key=baselines.get)
    result["activation_acc"] = act
    result["best_baseline"] = best_base_name
    result["best_baseline_acc"] = baselines[best_base_name]
    result["activation_margin_over_baseline"] = round(act - baselines[best_base_name], 3)

    result["marker_names"] = marker_names
    result["subtype_categories"] = subtype_cats
    result["partner_categories"] = partner_cats
    _save(args, result, t0)


def _save(args, result, t0):
    result["elapsed_sec"] = round(time.time() - t0, 1)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.model}_{args.principle}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"[{result['model']} {result['principle']}] "
          f"n={result['n_scenarios']} {result.get('class_counts')} "
          f"-> {path}  ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
