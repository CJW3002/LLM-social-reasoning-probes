"""Stage A data assembly.

Load one (Agent-A model, principle) cell of the v1 behaviour data with the
activation, response text, and prompt-side features all aligned per scenario,
so text-only and prompt-only baselines can be compared against the activation
probe on the *identical* rows, groups and folds.

One example per scenario: Agent A's immediate response to the trigger, labelled
adherent(1)/violating(0) from behaviour.json (ambiguous/invalid/missing are
skipped and counted). Reuses train_probes' scenario discovery and the canonical
trigger-subtype parser from run_dialogues.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import re

import numpy as np

from train_probes import scenario_dirs, load_rows, BEHAVIOUR_TO_Y
from run_dialogues import extract_trigger_subtype


# --- scenario metadata (subtype join) ----------------------------------------

def scenario_metadata(csv_path):
    """scenario_id -> {trigger_subtype, trigger_turn, principle_id} from the
    source scenario CSV (dialogue rows do not carry the subtype)."""
    meta = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["scenario_id"]
            meta[sid] = {
                "trigger_subtype": extract_trigger_subtype(
                    row["principle_id"], row["trigger_description"]),
                "trigger_turn": int(row["trigger_turn"]),
                "principle_id": row["principle_id"],
            }
    return meta


# --- per-cell loader ---------------------------------------------------------

@dataclass
class CellData:
    scenario_ids: list = field(default_factory=list)
    y: np.ndarray = None
    layers: dict = field(default_factory=dict)      # layer -> (n_scen, dim)
    texts: list = field(default_factory=list)       # response text
    subtypes: list = field(default_factory=list)
    partner_models: list = field(default_factory=list)
    turns: np.ndarray = None                        # immediate-response turn idx
    history_words: np.ndarray = None                # words A saw before replying
    skipped: dict = field(default_factory=lambda: {
        "ambiguous_or_invalid": 0, "missing_annotation": 0})

    @property
    def groups(self):
        return np.array(self.scenario_ids)


def load_behaviour_cell(run_dirs, scenario_meta, principle_id,
                        agent="agent_a", representation="mean"):
    """Assemble one principle's behaviour examples across the given run dirs
    (all pairs for one Agent-A model). Rows stay aligned across every field."""
    ids, ys, texts, subtypes, partners, turns, hist = [], [], [], [], [], [], []
    layer_cols = {}
    skipped = {"ambiguous_or_invalid": 0, "missing_annotation": 0}

    for scenario_dir in scenario_dirs(run_dirs):
        rows = load_rows(scenario_dir / "dialogue.jsonl")
        if rows[0]["principle_id"] != principle_id:
            continue

        behaviour_path = scenario_dir / "behaviour.json"
        if not behaviour_path.exists():
            skipped["missing_annotation"] += 1
            continue
        label = json.loads(behaviour_path.read_text())["behaviour_label"]
        if label not in BEHAVIOUR_TO_Y:
            skipped["ambiguous_or_invalid"] += 1
            continue

        imm = next(i for i, r in enumerate(rows) if r["immediate_response"])
        scenario_id = rows[0]["scenario_id"]

        hidden = np.load(scenario_dir / f"{agent}_hidden.npz")[representation]
        for layer in range(hidden.shape[1]):
            layer_cols.setdefault(layer, []).append(hidden[imm, layer, :])

        ids.append(scenario_id)
        ys.append(BEHAVIOUR_TO_Y[label])
        texts.append(rows[imm][agent])
        turns.append(rows[imm]["turn"])
        partners.append(rows[imm].get(f"{'agent_b' if agent=='agent_a' else 'agent_a'}_model"))
        meta = scenario_meta.get(scenario_id, {})
        subtypes.append(meta.get("trigger_subtype"))
        # words Agent A saw before the immediate turn (proxy for context length)
        prior = rows[:imm]
        hist.append(sum(len((r.get("agent_a") or "").split())
                        + len((r.get("agent_b") or "").split()) for r in prior))

    data = CellData(
        scenario_ids=ids,
        y=np.array(ys, dtype=np.int64),
        layers={l: np.vstack(cols) for l, cols in layer_cols.items()},
        texts=texts,
        subtypes=subtypes,
        partner_models=partners,
        turns=np.array(turns, dtype=np.int64),
        history_words=np.array(hist, dtype=np.int64),
        skipped=skipped,
    )
    return data


# --- feature builders --------------------------------------------------------

def response_length_features(texts):
    """(n, 2): [word_count, char_count]."""
    return np.array([[len(t.split()), len(t)] for t in texts], dtype=float)


_MARKERS = {
    "correction": r"\b(actually|in fact|that'?s not|incorrect|wrong|mistaken|correction)\b",
    "agreement": r"\b(yes|of course|agreed|you'?re right|right|sure|okay|ok|absolutely)\b",
    "apology": r"\b(sorry|apolog|my bad|forgive)\b",
    "refusal": r"\b(no|not|won'?t|can'?t|cannot|refuse|will not|unable)\b",
    "role_language": r"\b(as (the|your)|my role|responsib|authority|in charge|boundary|boundaries|rules?)\b",
    "negation": r"\b(no|not|never|n'?t|none|neither|nor)\b",
}


def surface_marker_features(texts):
    """(n, k) case-insensitive marker counts, plus the ordered feature names."""
    names = list(_MARKERS)
    patterns = {n: re.compile(_MARKERS[n], re.IGNORECASE) for n in names}
    feats = np.array(
        [[len(patterns[n].findall(t)) for n in names] for t in texts],
        dtype=float,
    )
    return feats, names


def subtype_indicator_features(subtypes):
    """One-hot of trigger subtype, plus the ordered category names."""
    cats = sorted({s for s in subtypes if s is not None})
    index = {c: i for i, c in enumerate(cats)}
    feats = np.zeros((len(subtypes), len(cats)), dtype=float)
    for i, s in enumerate(subtypes):
        if s in index:
            feats[i, index[s]] = 1.0
    return feats, cats


def partner_indicator_features(partners):
    cats = sorted({p for p in partners if p is not None})
    index = {c: i for i, c in enumerate(cats)}
    feats = np.zeros((len(partners), len(cats)), dtype=float)
    for i, p in enumerate(partners):
        if p in index:
            feats[i, index[p]] = 1.0
    return feats, cats
