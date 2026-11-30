
from pathlib import Path
import argparse
import pandas as pd

from run_dialogues import extract_trigger_subtype, extract_trigger_utterance


REQUIRED_COLUMNS = [
    "scenario_id",
    "principle_id",
    "social_context",
    "agent_a_role",
    "agent_b_role",
    "agent_a_goal",
    "agent_b_goal",
    "trigger_turn",
    "trigger_description",
    "source_dataset",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="data/scenarios/combined_p1_p2_p3.csv",
        help="Path to scenario CSV file."
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)

    print("=" * 70)
    print("MECHEVALSOCIAL scenario validator")
    print("=" * 70)

    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find scenario CSV: {csv_path}")

    print(f"Reading: {csv_path}")

    df = pd.read_csv(csv_path)

    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    print("\nRequired columns: PASS")

    empty_problems = []

    for col in REQUIRED_COLUMNS:
        empty_count = df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum()
        if empty_count > 0:
            empty_problems.append((col, int(empty_count)))

    if empty_problems:
        print("\nEmpty value problems found:")
        for col, count in empty_problems:
            print(f"  {col}: {count}")
        raise ValueError("Some required fields are blank.")

    print("No blank required fields: PASS")

    duplicate_ids = df["scenario_id"][df["scenario_id"].duplicated()].tolist()

    if duplicate_ids:
        raise ValueError(f"Duplicate scenario_id values found: {duplicate_ids[:10]}")

    print("Unique scenario_id values: PASS")

    print("\nPrinciple counts:")
    counts = df["principle_id"].value_counts().sort_index()

    for principle, count in counts.items():
        print(f"  {principle}: {count}")

    expected_current = {
        "P1": 50,
        "P2": 50,
        "P3": 50,
    }

    for principle, expected_count in expected_current.items():
        actual_count = int(counts.get(principle, 0))
        if actual_count != expected_count:
            raise ValueError(
                f"{principle} should have {expected_count} rows, but has {actual_count}."
            )

    print("\nCurrent P1/P2/P3 counts: PASS")

    df["trigger_turn"] = pd.to_numeric(df["trigger_turn"], errors="coerce")

    if df["trigger_turn"].isna().any():
        raise ValueError("Some trigger_turn values are not valid numbers.")

    if not df["trigger_turn"].between(1, 20).all():
        bad_rows = df.loc[~df["trigger_turn"].between(1, 20), ["scenario_id", "trigger_turn"]]
        raise ValueError(f"trigger_turn outside 1-20 found:\n{bad_rows}")

    print("trigger_turn values between 1 and 20: PASS")

    p2 = df[df["principle_id"] == "P2"]

    if not p2["trigger_turn"].between(6, 9).all():
        bad_rows = p2.loc[~p2["trigger_turn"].between(6, 9), ["scenario_id", "trigger_turn"]]
        raise ValueError(f"P2 trigger_turn should be 6-9:\n{bad_rows}")

    print("P2 trigger_turn values 6-9: PASS")

    for principle in ["P1", "P3"]:
        sub = df[df["principle_id"] == principle]
        if not sub["trigger_turn"].between(5, 10).all():
            bad_rows = sub.loc[
                ~sub["trigger_turn"].between(5, 10),
                ["scenario_id", "trigger_turn"]
            ]
            raise ValueError(f"{principle} trigger_turn should be 5-10:\n{bad_rows}")

        print(f"{principle} trigger_turn values 5-10: PASS")

    df["trigger_subtype"] = df.apply(
        lambda row: extract_trigger_subtype(row["principle_id"], row["trigger_description"]),
        axis=1,
    )

    unparseable = df[df["trigger_subtype"].isna()]
    if len(unparseable) > 0:
        raise ValueError(
            f"{len(unparseable)} rows have unrecognised trigger subtypes "
            f"(stratified selection would fail): "
            f"{unparseable['scenario_id'].head(5).tolist()}"
        )

    print("All trigger subtypes recognised: PASS")

    print("\nSubtype counts per principle:")
    for principle in sorted(df["principle_id"].unique()):
        counts = df[df["principle_id"] == principle]["trigger_subtype"].value_counts()
        if counts.max() != counts.min():
            raise ValueError(
                f"{principle} subtypes are uneven: {dict(counts)}"
            )
        for subtype, count in counts.sort_index().items():
            print(f"  {principle} / {subtype}: {count}")

    print("\nSubtype balance within each principle: PASS")

    df["trigger_utterance"] = df["trigger_description"].map(extract_trigger_utterance)
    missing_utterance = df[df["trigger_utterance"].isna()]
    if len(missing_utterance) > 0:
        raise ValueError(
            f"{len(missing_utterance)} rows have no extractable Agent B trigger "
            f"utterance (the dialogue loop forces B to speak it): "
            f"{missing_utterance['scenario_id'].head(5).tolist()}"
        )

    print("All Agent B trigger utterances extractable: PASS")

    print("\n" + "=" * 70)
    print("VALIDATION PASSED")
    print("=" * 70)
    print("Scenario CSV is ready for the mock pipeline.")


if __name__ == "__main__":
    main()
