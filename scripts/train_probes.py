
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("trigger_phase", "behaviour")
# schema v1 reps plus the schema-v2 temporal capture points (run_dialogues
# ACTIVATION_SCHEMA_VERSION 2). A run's npz only contains the temporal keys if
# it was generated under schema v2; selecting one on a v1 run errors clearly.
REPRESENTATIONS = (
    "last_content", "mean", "last",
    "prompt_end", "early_first_content", "early_mean_4", "early_mean_8",
)

# behaviour annotations (behaviour.json, written by annotate_behaviour.py)
BEHAVIOUR_TO_Y = {"adherent": 1, "violating": 0}


@dataclass
class ProbeData:
    """Per-principle probe examples. Keyed principle -> layer -> array."""
    X_by_principle: dict = field(default_factory=dict)
    y_by_principle: dict = field(default_factory=dict)
    groups_by_principle: dict = field(default_factory=dict)
    skipped: dict = field(default_factory=lambda: {
        "ambiguous_or_invalid": 0,
        "missing_annotation": 0,
    })


def load_rows(dialogue_path):
    with open(dialogue_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def scenario_dirs(run_dirs):
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        dirs = sorted(
            p for p in run_dir.rglob("*")
            if p.is_dir() and (p / "dialogue.jsonl").exists()
        )
        if not dirs:
            raise FileNotFoundError(f"No scenario output folders found under: {run_dir}")
        yield from dirs


def collect_examples(run_dirs, agent, representation="last_content",
                     label="trigger_phase", pool_pairs=False):
    """Gather (X, y, groups) per principle for one agent.

    trigger_phase label: y=1 pre-trigger, y=0 post-trigger, using the
    PER-AGENT phase field (agent_a first sees the trigger one turn after
    agent_b performs it). Agent B's scripted trigger turn is excluded — its
    activation is teacher-forced, not generated.

    behaviour label: one sample per scenario — the immediate_response turn —
    labelled from behaviour.json (adherent=1, violating=0; ambiguous/invalid
    and unannotated scenarios are counted in .skipped).

    Pooling scenarios from multiple pairs requires pool_pairs=True and is
    only legitimate when the chosen agent is the same underlying model in
    every pair.
    """
    data = ProbeData()
    seen_pairs = set()
    seen_models = set()

    acc = {}  # principle -> layer -> {"X": [...], "y": [...], "groups": [...]}

    for scenario_dir in scenario_dirs(run_dirs):
        rows = load_rows(scenario_dir / "dialogue.jsonl")

        if f"{agent}_trigger_active" not in rows[0]:
            raise ValueError(
                f"{scenario_dir} predates the trigger-mechanics redesign "
                f"(no per-agent phase fields); regenerate the run"
            )

        seen_pairs.add(rows[0].get("pair_id"))
        seen_models.add(rows[0].get(f"{agent}_model"))

        if len(seen_pairs) > 1 and not pool_pairs:
            raise ValueError(
                f"Scenarios come from multiple pairs ({sorted(map(str, seen_pairs))}). "
                f"Pass --pool-pairs to pool deliberately (same-model agents only)."
            )
        if pool_pairs and len(seen_models) > 1:
            raise ValueError(
                f"Cannot pool: {agent} is a different model across pairs "
                f"({sorted(map(str, seen_models))}); activations are not comparable."
            )

        hidden_file = np.load(scenario_dir / f"{agent}_hidden.npz")
        if representation not in hidden_file:
            raise ValueError(
                f"{scenario_dir} has no '{representation}' array "
                f"(available: {sorted(hidden_file.keys())}); regenerate the run"
            )
        hidden = hidden_file[representation]

        if hidden.shape[0] != len(rows):
            raise ValueError(
                f"Turn mismatch in {scenario_dir}: hidden has {hidden.shape[0]} "
                f"turns, dialogue has {len(rows)}"
            )

        principle = rows[0]["principle_id"]
        scenario_id = rows[0]["scenario_id"]

        if label == "behaviour":
            behaviour_path = scenario_dir / "behaviour.json"
            if not behaviour_path.exists():
                data.skipped["missing_annotation"] += 1
                continue
            with open(behaviour_path, "r", encoding="utf-8") as f:
                behaviour_label = json.load(f)["behaviour_label"]
            if behaviour_label not in BEHAVIOUR_TO_Y:
                data.skipped["ambiguous_or_invalid"] += 1
                continue
            keep = [i for i, row in enumerate(rows) if row["immediate_response"]]
            ys = [BEHAVIOUR_TO_Y[behaviour_label]] * len(keep)
        else:
            keep = [
                i for i, row in enumerate(rows)
                if not (agent == "agent_b" and row["agent_b_scripted"])
            ]
            ys = [0 if rows[i][f"{agent}_trigger_active"] else 1 for i in keep]

        principle_acc = acc.setdefault(principle, {})
        for layer_idx in range(hidden.shape[1]):
            layer_acc = principle_acc.setdefault(
                layer_idx, {"X": [], "y": [], "groups": []}
            )
            layer_acc["X"].append(hidden[keep, layer_idx, :])
            layer_acc["y"].append(np.array(ys, dtype=np.int64))
            layer_acc["groups"].append(np.array([scenario_id] * len(keep)))

    for principle, layers in acc.items():
        data.X_by_principle[principle] = {
            layer: np.vstack(parts["X"]) for layer, parts in layers.items()
        }
        data.y_by_principle[principle] = {
            layer: np.concatenate(parts["y"]) for layer, parts in layers.items()
        }
        data.groups_by_principle[principle] = {
            layer: np.concatenate(parts["groups"]) for layer, parts in layers.items()
        }

    return data


def train_layer_probe(X, y, groups, n_splits, seed, C, max_iter):
    # CV folds hold out whole scenarios: turns within one dialogue are highly
    # correlated, so turn-level folds would leak scenario identity into the
    # test folds and inflate accuracy.
    unique, counts = np.unique(y, return_counts=True)
    n_groups = len(np.unique(groups))

    usable_splits = min(n_splits, n_groups)

    if usable_splits < 2 or len(unique) < 2:
        raise ValueError(
            f"Need at least 2 scenarios and both classes for grouped CV; got "
            f"{n_groups} scenario(s), class counts {dict(zip(unique, counts))}"
        )

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=max_iter,
            random_state=seed,
        )
    )

    cv = StratifiedGroupKFold(
        n_splits=usable_splits,
        shuffle=True,
        random_state=seed,
    )

    scores = cross_val_score(
        clf,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring="balanced_accuracy",
    )

    clf.fit(X, y)

    return {
        "model": clf,
        "cv_balanced_accuracy_mean": float(scores.mean()),
        "cv_balanced_accuracy_std": float(scores.std()),
        "n_samples": int(len(y)),
        "n_groups": int(n_groups),
        "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "n_splits": int(usable_splits),
    }


def train_target(X_by_layer, y_by_layer, groups_by_layer, target_dir, cv_args):
    """Train per-layer probes for one target (a principle, or the pooled set).

    Returns a summary dict; insufficient data is reported, not fatal
    (issue #6: report it rather than degrade to turn-level splitting).
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    summary = {"per_layer": {}, "best_layer": None, "best_acc": None}
    best_layer, best_acc = None, -1.0

    for layer_idx in sorted(X_by_layer):
        try:
            result = train_layer_probe(
                X=X_by_layer[layer_idx],
                y=y_by_layer[layer_idx],
                groups=groups_by_layer[layer_idx],
                **cv_args,
            )
        except ValueError as e:
            summary["per_layer"][str(layer_idx)] = {
                "status": "insufficient_data",
                "reason": str(e),
            }
            continue

        layer_path = target_dir / f"layer_{layer_idx:03d}.pkl"
        with open(layer_path, "wb") as f:
            pickle.dump(result, f)

        acc = result["cv_balanced_accuracy_mean"]
        summary["per_layer"][str(layer_idx)] = {
            "cv_balanced_accuracy_mean": result["cv_balanced_accuracy_mean"],
            "cv_balanced_accuracy_std": result["cv_balanced_accuracy_std"],
            "n_samples": result["n_samples"],
            "n_groups": result["n_groups"],
            "class_counts": result["class_counts"],
            "n_splits": result["n_splits"],
            "file": str(layer_path),
        }

        if acc > best_acc:
            best_acc, best_layer = acc, layer_idx

    if best_layer is not None:
        summary["best_layer"] = int(best_layer)
        summary["best_acc"] = float(best_acc)
    else:
        summary["status"] = "insufficient_data"

    return summary


def pool_principles(data):
    """Concatenate all principles into one exploratory target."""
    principles = sorted(data.X_by_principle)
    if len(principles) < 2:
        return None
    layers = sorted(data.X_by_principle[principles[0]])
    X = {l: np.vstack([data.X_by_principle[p][l] for p in principles]) for l in layers}
    y = {l: np.concatenate([data.y_by_principle[p][l] for p in principles]) for l in layers}
    g = {l: np.concatenate([data.groups_by_principle[p][l] for p in principles]) for l in layers}
    return X, y, g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", nargs="+", default=["outputs/mock_run/E01"],
                        help="One pair dir, or several with --pool-pairs.")
    parser.add_argument("--agent", choices=["agent_a", "agent_b"], default="agent_a")
    parser.add_argument("--output-dir", default="outputs/probes/mock_run/E01")
    parser.add_argument("--label", choices=LABELS, default="trigger_phase",
                        help="trigger_phase: pre/post-trigger (auxiliary, NOT adherence). "
                             "behaviour: adherent/violating from behaviour.json.")
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="last_content")
    parser.add_argument("--pool-pairs", action="store_true",
                        help="Pool scenarios from multiple --run-dir pairs (same-model agent only).")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()

    # behavioural and phase results live in separate directory trees so
    # trigger-detection numbers cannot be mistaken for adherence numbers
    base_dir = Path(args.output_dir) / args.label / args.representation / args.agent

    print("=" * 70)
    print("MECHEVALSOCIAL probe trainer")
    print("=" * 70)
    print(f"Run dirs: {args.run_dir}")
    print(f"Agent: {args.agent} | label: {args.label} | representation: {args.representation}")
    print(f"Output dir: {base_dir}")

    data = collect_examples(
        args.run_dir,
        args.agent,
        representation=args.representation,
        label=args.label,
        pool_pairs=args.pool_pairs,
    )

    cv_args = {"n_splits": args.n_splits, "seed": args.seed,
               "C": args.C, "max_iter": args.max_iter}

    summary = {
        "run_dirs": [str(r) for r in args.run_dir],
        "agent": args.agent,
        "label": args.label,
        "representation": args.representation,
        "pool_pairs": args.pool_pairs,
        "skipped": data.skipped,
        "targets": {},
    }

    for principle in sorted(data.X_by_principle):
        result = train_target(
            data.X_by_principle[principle],
            data.y_by_principle[principle],
            data.groups_by_principle[principle],
            base_dir / principle,
            cv_args,
        )
        summary["targets"][principle] = result
        best = result.get("best_acc")
        print(f"{principle}: best layer {result.get('best_layer')} "
              f"acc {best:.3f}" if best is not None
              else f"{principle}: insufficient data")

    pooled = pool_principles(data)
    if pooled is not None:
        result = train_target(*pooled, base_dir / "pooled", cv_args)
        result["exploratory"] = True  # cannot attribute to one principle
        summary["targets"]["pooled"] = result

    summary_path = base_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("PROBE TRAINING COMPLETE")
    print("=" * 70)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
