"""Fix 1: probe CV must hold out whole scenarios (no leakage across turns)."""
import json

import numpy as np
import pytest

import train_probes as tp


def make_leaky_dataset(n_scenarios=12, n_turns=20, dim=32, seed=0):
    """Data where the only usable signal is scenario-local.

    Each scenario has its own offset and its own (random) pre/post direction,
    so a linear probe can separate pre/post *within* scenarios it saw during
    training, but there is no direction that generalises to unseen scenarios.
    Turn-level CV therefore looks great; scenario-level CV is at chance.
    """
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []

    for s in range(n_scenarios):
        mu = rng.normal(0, 5, size=dim)
        direction = rng.normal(0, 1, size=dim)
        direction = 3.0 * direction / np.linalg.norm(direction)

        for turn in range(n_turns):
            label = 1 if turn < n_turns // 2 else 0
            sign = 1.0 if label == 1 else -1.0
            X.append(mu + sign * direction + rng.normal(0, 0.1, size=dim))
            y.append(label)
            groups.append(f"S{s:03d}")

    return np.array(X), np.array(y, dtype=np.int64), np.array(groups)


def test_ungrouped_cv_is_inflated_on_leaky_data():
    """Documents the leakage this fix addresses (does not test our code)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, _ = make_leaky_dataset()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=82)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")

    assert scores.mean() > 0.9


def test_grouped_cv_is_at_chance_on_leaky_data():
    X, y, groups = make_leaky_dataset()

    result = tp.train_layer_probe(
        X=X, y=y, groups=groups, n_splits=5, seed=82, C=1.0, max_iter=1000,
    )

    assert result["cv_balanced_accuracy_mean"] < 0.75


def test_grouped_cv_still_detects_real_signal():
    """A direction shared across scenarios must still be found."""
    rng = np.random.default_rng(1)
    X, y, groups = [], [], []
    shared = np.zeros(32)
    shared[0] = 4.0

    for s in range(12):
        mu = rng.normal(0, 1, size=32)
        for turn in range(20):
            label = 1 if turn < 10 else 0
            sign = 1.0 if label == 1 else -1.0
            X.append(mu + sign * shared + rng.normal(0, 0.5, size=32))
            y.append(label)
            groups.append(f"S{s:03d}")

    result = tp.train_layer_probe(
        X=np.array(X), y=np.array(y), groups=np.array(groups),
        n_splits=5, seed=82, C=1.0, max_iter=1000,
    )

    assert result["cv_balanced_accuracy_mean"] > 0.9


def test_n_splits_capped_by_group_count():
    X, y, groups = make_leaky_dataset(n_scenarios=3)

    result = tp.train_layer_probe(
        X=X, y=y, groups=groups, n_splits=5, seed=82, C=1.0, max_iter=1000,
    )

    assert result["n_splits"] == 3


def test_single_group_raises():
    X, y, groups = make_leaky_dataset(n_scenarios=1)

    with pytest.raises(ValueError):
        tp.train_layer_probe(
            X=X, y=y, groups=groups, n_splits=5, seed=82, C=1.0, max_iter=1000,
        )


# collect_examples behaviour is covered in test_probe_pipeline.py under the
# per-agent-label contract; this file keeps the CV-methodology tests.
