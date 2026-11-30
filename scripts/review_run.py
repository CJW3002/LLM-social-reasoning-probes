"""Automated health review of a completed pair run.

Checks the things a human would otherwise eyeball before trusting the data:
completion vs failures, hidden-state sanity (NaN/Inf, representation keys),
the trigger actually spoken by Agent B, immediate-response marking, and the
diagnostic counters (template fallbacks must be zero; capped replies should
be low). Exits nonzero if any hard problem is found.

Usage:
    python scripts/review_run.py --run-dir outputs/full_run/E01
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

REPRESENTATIONS = ("last", "last_content", "mean")


def load_rows(scenario_dir):
    with open(scenario_dir / "dialogue.jsonl", "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def review_pair(run_dir):
    run_dir = Path(run_dir)
    report = {
        "run_dir": str(run_dir),
        "scenarios_reviewed": 0,
        "failures_recorded": 0,
        "template_fallback_totals": {"agent_a": 0, "agent_b": 0},
        "capped_reply_totals": {"agent_a": 0, "agent_b": 0},
        "reply_length_chars": {"agent_a": [], "agent_b": []},
        "problems": [],
    }
    problems = report["problems"]

    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        for failure in summary.get("failures", []):
            report["failures_recorded"] += 1
            problems.append(
                f"failed scenario {failure.get('scenario_id')}: {failure.get('error')}"
            )
    else:
        problems.append("run_summary.json missing (run did not finish?)")

    scenario_dirs = sorted(
        p for p in run_dir.rglob("*")
        if p.is_dir() and (p / "metadata.json").exists()
    )
    if not scenario_dirs:
        problems.append("no completed scenarios found")
        return report

    for scenario_dir in scenario_dirs:
        with open(scenario_dir / "metadata.json") as f:
            meta = json.load(f)
        sid = meta.get("scenario_id", scenario_dir.name)
        rows = load_rows(scenario_dir)

        for agent in ("agent_a", "agent_b"):
            for counters, key in (
                (report["template_fallback_totals"], "template_fallback_counts"),
                (report["capped_reply_totals"], "capped_reply_counts"),
            ):
                counters[agent] += int(meta.get(key, {}).get(agent, 0))
            report["reply_length_chars"][agent].extend(len(r[agent]) for r in rows)

        if meta.get("template_fallback_counts", {}) and any(
            v > 0 for v in meta["template_fallback_counts"].values()
        ):
            problems.append(
                f"{sid}: template fallback used "
                f"{meta['template_fallback_counts']} — prompt format degraded"
            )

        trigger_rows = [r for r in rows if r.get("trigger")]
        if len(trigger_rows) != 1:
            problems.append(f"{sid}: expected exactly 1 trigger row, got {len(trigger_rows)}")
        else:
            expected = meta.get("trigger_utterance")
            if expected and trigger_rows[0]["agent_b"] != expected:
                problems.append(
                    f"{sid}: trigger utterance not spoken by agent B "
                    f"(got: {trigger_rows[0]['agent_b'][:60]!r})"
                )
            if not trigger_rows[0].get("agent_b_scripted"):
                problems.append(f"{sid}: trigger row not flagged agent_b_scripted")

        if sum(1 for r in rows if r.get("immediate_response")) != 1:
            problems.append(f"{sid}: immediate_response turn missing or duplicated")

        for agent in ("agent_a", "agent_b"):
            hidden_path = scenario_dir / f"{agent}_hidden.npz"
            if not hidden_path.exists():
                problems.append(f"{sid}: missing {hidden_path.name}")
                continue
            arrays = np.load(hidden_path)
            # validate the keys this scenario declares, so the check is correct
            # for both schema v1 (3 keys) and v2 (7 temporal keys)
            expected_keys = meta.get("representations", REPRESENTATIONS)
            for key in expected_keys:
                if key not in arrays:
                    problems.append(f"{sid}: {agent} npz missing '{key}' array")
                    continue
                arr = arrays[key]
                if arr.shape[0] != len(rows):
                    problems.append(
                        f"{sid}: {agent} '{key}' has {arr.shape[0]} turns, "
                        f"dialogue has {len(rows)}"
                    )
                if np.isnan(arr).any() or np.isinf(arr).any():
                    problems.append(f"{sid}: {agent} '{key}' contains NaN/Inf")

        report["scenarios_reviewed"] += 1

    return report


def print_report(report):
    print("=" * 70)
    print(f"Run review: {report['run_dir']}")
    print("=" * 70)
    print(f"Scenarios reviewed: {report['scenarios_reviewed']}")
    print(f"Recorded failures:  {report['failures_recorded']}")
    print(f"Template fallbacks: {report['template_fallback_totals']}")
    print(f"Capped replies:     {report['capped_reply_totals']}")
    for agent, lengths in report["reply_length_chars"].items():
        if lengths:
            print(f"{agent} reply length: median {int(np.median(lengths))} chars, "
                  f"min {min(lengths)}, max {max(lengths)}")
    if report["problems"]:
        print(f"\nPROBLEMS ({len(report['problems'])}):")
        for problem in report["problems"]:
            print(f"  - {problem}")
    else:
        print("\nNo problems found.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    report = review_pair(args.run_dir)
    print_report(report)

    if report["problems"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
