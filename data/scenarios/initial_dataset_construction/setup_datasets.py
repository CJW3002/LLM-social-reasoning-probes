"""
Download the SOTOPIA source data used for the initial scenario-bank construction.

Only SOTOPIA is retained here because it is the dataset source actually used to
mine the role-authority, common-ground and de-escalation candidates that fed the
initial 150-scenario bank. Other datasets listed in dataset_sources.yaml belong
to the earlier six-principle project plan and were not used for this bank.
"""

import json
from pathlib import Path

# Repository root: <root>/data/scenarios/initial_dataset_construction/setup_datasets.py
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def setup_sotopia():
    """Download the published SOTOPIA episodes and benchmark-agent records."""
    print("\n[SOTOPIA]")
    dest_dir = DATA / "sotopia"
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError:
        print("  [error] `datasets` is required for this provenance helper.")
        print("          Install it with: python -m pip install datasets")
        return False

    # These are the two SOTOPIA files used by the retained mining notebook.
    for label, fname in [
        ("episodes", "sotopia_episodes_v1.jsonl"),
        ("agents", "benchmark_agents.json"),
    ]:
        out = dest_dir / f"{label}.jsonl"
        if out.exists():
            print(f"  [skip] {out.relative_to(ROOT)} already exists")
            continue

        try:
            ds = load_dataset("cmu-lti/sotopia", data_files={"train": fname})
            rows = ds["train"]
            with open(out, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  saved {len(rows):,} rows -> {out.relative_to(ROOT)}")
        except Exception as exc:
            print(f"  [error] loading {fname}: {exc}")
            return False

    return True


def verify_downloads():
    """Report whether the two SOTOPIA files expected by Run.ipynb are present."""
    print("\n--- SOTOPIA download check --------------------------")
    dest_dir = DATA / "sotopia"
    expected = [dest_dir / "episodes.jsonl", dest_dir / "agents.jsonl"]

    all_present = True
    for path in expected:
        if path.exists():
            size_kb = path.stat().st_size // 1024
            print(f"  OK  {path.relative_to(ROOT)} ({size_kb:,} KB)")
        else:
            all_present = False
            print(f"  MISSING  {path.relative_to(ROOT)}")

    return all_present


def main():
    print("Setting up the SOTOPIA source used for initial scenario construction")
    print(f"Root: {ROOT}")
    setup_sotopia()
    verify_downloads()


if __name__ == "__main__":
    main()
