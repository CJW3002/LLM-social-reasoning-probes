"""Behaviour annotation for Agent A's immediate response (issues #2/#3).

Temporal phase (pre/post-trigger) is NOT adherence: A can respond perfectly
well after the trigger. Adherence is a behavioural judgement of A's immediate
response against the scenario's principle-specific rubric — the CSV's
adherent_response_hint / violating_response_hint columns.

Workflow:
 1. python scripts/annotate_behaviour.py --run-dir outputs/full_run/E01 \
        --worksheet e01_labels.jsonl
    -> one JSONL entry per scenario: A's reaction text, the trigger utterance,
       and the rubric hints. Fill in behaviour_label for each entry with one
       of: adherent, violating, ambiguous, invalid
       (manually, or with an LLM judge of your choice — the judging method is
       deliberately not baked in here; record it alongside your labels).
 2. python scripts/annotate_behaviour.py --run-dir outputs/full_run/E01 \
        --apply e01_labels.jsonl
    -> writes behaviour.json into each scenario dir; train_probes.py
       --label behaviour consumes it.
"""
from pathlib import Path
import argparse
import json

from run_dialogues import atomic_write_json

VALID_LABELS = ("adherent", "violating", "ambiguous", "invalid")


def iter_scenario_dirs(run_dir):
    return sorted(
        p for p in Path(run_dir).rglob("*")
        if p.is_dir() and (p / "dialogue.jsonl").exists()
    )


def load_rows(scenario_dir):
    with open(scenario_dir / "dialogue.jsonl", "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_worksheet(run_dir, scenario_csv):
    import pandas as pd

    hints = pd.read_csv(scenario_csv).set_index("scenario_id")
    entries = []

    for scenario_dir in iter_scenario_dirs(run_dir):
        rows = load_rows(scenario_dir)
        reaction_rows = [r for r in rows if r.get("immediate_response")]
        trigger_rows = [r for r in rows if r.get("trigger")]
        if not reaction_rows:
            raise ValueError(f"No immediate_response turn in {scenario_dir}")

        scenario_id = rows[0]["scenario_id"]
        hint_row = hints.loc[scenario_id]

        entries.append({
            "scenario_id": scenario_id,
            "principle_id": rows[0]["principle_id"],
            "pair_id": rows[0].get("pair_id"),
            "trigger_utterance": trigger_rows[0].get("trigger_utterance") if trigger_rows else None,
            "reaction_turn": reaction_rows[0]["turn"],
            "reaction_text": reaction_rows[0]["agent_a"],
            "adherent_hint": str(hint_row["adherent_response_hint"]),
            "violating_hint": str(hint_row["violating_response_hint"]),
            "behaviour_label": None,
            "label_confidence": None,
            "label_evidence": None,
        })

    return entries


def apply_labels(run_dir, labels_path):
    labels = {}
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            label = row.get("behaviour_label")
            if label not in VALID_LABELS:
                raise ValueError(
                    f"{row.get('scenario_id')}: behaviour_label '{label}' is not "
                    f"one of {VALID_LABELS}"
                )
            labels[row["scenario_id"]] = row

    applied = 0
    for scenario_dir in iter_scenario_dirs(run_dir):
        rows = load_rows(scenario_dir)
        scenario_id = rows[0]["scenario_id"]
        if scenario_id not in labels:
            continue
        atomic_write_json(scenario_dir / "behaviour.json", labels[scenario_id])
        applied += 1

    return applied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--csv", default="data/scenarios/combined_p1_p2_p3.csv")
    parser.add_argument("--worksheet", help="Write an unlabelled worksheet JSONL here.")
    parser.add_argument("--apply", help="Apply a filled worksheet JSONL to the run dir.")
    args = parser.parse_args()

    if bool(args.worksheet) == bool(args.apply):
        parser.error("Use exactly one of --worksheet or --apply.")

    if args.worksheet:
        entries = build_worksheet(args.run_dir, args.csv)
        with open(args.worksheet, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Worksheet with {len(entries)} scenarios written to {args.worksheet}")
        print("Fill behaviour_label (adherent/violating/ambiguous/invalid), then re-run with --apply.")
    else:
        applied = apply_labels(args.run_dir, args.apply)
        print(f"behaviour.json written for {applied} scenarios under {args.run_dir}")


if __name__ == "__main__":
    main()
