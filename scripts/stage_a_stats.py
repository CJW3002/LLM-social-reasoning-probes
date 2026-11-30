"""Stage A statistics core.

Leakage-free grouped cross-validation, out-of-fold evaluation, scenario-level
label permutation with a max-over-layers null, Benjamini-Hochberg FDR, and a
scenario-level bootstrap CI. Kept dependency-light (numpy + sklearn) so it runs
on the laptop venv with no torch/statsmodels.

Design rule for no leakage: callers pass an *estimator factory* (a zero-arg
callable returning a fresh sklearn Pipeline) plus the RAW features. Every
preprocessing step (scaler, TF-IDF vectoriser, ...) is therefore fit inside the
training fold only. Nothing is fit on the whole dataset before splitting.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold


def _as_indexable(X):
    """Return something that supports fancy integer indexing for both numeric
    arrays and lists of raw text."""
    if isinstance(X, np.ndarray):
        return X
    return np.array(X, dtype=object)


def n_usable_splits(groups, n_splits):
    return int(min(n_splits, len(np.unique(groups))))


def grouped_cv_indices(y, groups, n_splits, seed):
    """Deterministic StratifiedGroupKFold folds, capped at what the data can
    support and reduced further if the splitter still cannot stratify.

    Groups (scenario ids) are never split across train/test: turns within one
    dialogue are correlated, so a group spanning the split would leak. Splits
    are capped by the group count and the minority-class member count, then
    decremented on any residual ValueError (small, imbalanced cells) down to 2;
    if even 2 folds are impossible, returns [] and the caller treats the cell as
    unscorable (chance).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    _, counts = np.unique(y, return_counts=True)
    usable = min(n_usable_splits(groups, n_splits), int(counts.min()))
    while usable >= 2:
        try:
            cv = StratifiedGroupKFold(n_splits=usable, shuffle=True,
                                      random_state=seed)
            return list(cv.split(np.zeros(len(y)), y, groups))
        except ValueError:
            usable -= 1
    return []


def evaluate_cv(make_estimator, X, y, groups, n_splits, seed):
    """Grouped CV with a fresh estimator per fold; returns fold balanced
    accuracies plus out-of-fold predictions aligned to the input order."""
    X = _as_indexable(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    folds = grouped_cv_indices(y, groups, n_splits, seed)

    oof_pred = np.full(len(y), -1, dtype=np.int64)
    fold_scores = []
    for train_idx, test_idx in folds:
        # A whole class can land inside one multi-row group (a scenario shared
        # across partners), leaving a fold's train single-class — that fold
        # carries no information and is skipped rather than crashing the fit.
        if len(np.unique(y[train_idx])) < 2:
            continue
        est = make_estimator()
        est.fit(X[train_idx], y[train_idx])
        pred = est.predict(X[test_idx])
        oof_pred[test_idx] = pred
        fold_scores.append(balanced_accuracy_score(y[test_idx], pred))

    if not fold_scores:
        return {
            "fold_scores": np.array([]), "mean": 0.5, "std": 0.0,
            "oof_pred": oof_pred, "oof_true": y, "n_splits": 0,
        }

    fold_scores = np.array(fold_scores, dtype=float)
    return {
        "fold_scores": fold_scores,
        "mean": float(fold_scores.mean()),
        "std": float(fold_scores.std()),
        "oof_pred": oof_pred,
        "oof_true": y,
        "n_splits": len(fold_scores),
    }


def benjamini_hochberg(pvals, alpha=0.05):
    """Benjamini-Hochberg step-up FDR control.

    Returns (reject_mask, qvalues) in the original ordering. q-values are the
    BH-adjusted p-values (monotone, never below the raw p-value).
    """
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    ranks = np.arange(1, m + 1)

    # adjusted p-values, enforced monotone from the largest rank down
    q_sorted = ranked * m / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    reject_sorted = q_sorted <= alpha

    reject = np.zeros(m, dtype=bool)
    q = np.empty(m, dtype=float)
    reject[order] = reject_sorted
    q[order] = q_sorted
    return reject, q


def permute_labels_by_group(y, groups, rng):
    """Shuffle labels at the group (scenario) level: every turn in a scenario
    keeps a single shuffled label, and the multiset of per-scenario labels is
    preserved. This destroys the feature-label link while respecting the group
    structure the CV relies on.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    group_label = {g: y[groups == g][0] for g in uniq}
    shuffled = np.array([group_label[g] for g in uniq])
    rng.shuffle(shuffled)
    mapping = dict(zip(uniq, shuffled))
    return np.array([mapping[g] for g in groups], dtype=y.dtype)


def permute_labels_rowwise(y, rng):
    """Independent-row label shuffle. The scenario-level null for behaviour
    labels, which vary by partner within a shared scenario id: class balance is
    preserved, the feature-label link destroyed, group structure (used by the
    CV) untouched."""
    y = np.asarray(y)
    perm = y.copy()
    rng.shuffle(perm)
    return perm


def _max_layer_stat(layers, y, groups, make_estimator, n_splits, seed):
    best_layer, best = None, -np.inf
    for layer, X in layers.items():
        mean = evaluate_cv(make_estimator, X, y, groups, n_splits, seed)["mean"]
        if mean > best:
            best, best_layer = mean, layer
    return best, best_layer


def max_layer_permutation_test(layers, y, groups, make_estimator,
                               n_perm, n_splits, seed, permute_mode="row"):
    """Permutation test on the max-over-layers balanced accuracy.

    The statistic is max_layer CV balanced accuracy — the same quantity the
    probe pipeline reports as best_acc. The null permutes labels; the SAME
    permutation is applied across all layers each iteration, so the
    max-over-layers selection is corrected for. p is add-one smoothed.

    permute_mode: "row" (independent-row shuffle; the null for partner-level
    behaviour labels) or "group" (label constant within a group; for
    group-constant labels such as one-label-per-scenario designs).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    observed, best_layer = _max_layer_stat(
        layers, y, groups, make_estimator, n_splits, seed)

    permute = permute_labels_rowwise if permute_mode == "row" else (
        lambda yy, r: permute_labels_by_group(yy, groups, r))

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        yp = permute(y, rng)
        stat, _ = _max_layer_stat(
            layers, yp, groups, make_estimator, n_splits, seed)
        null[i] = stat

    p = (1 + int(np.sum(null >= observed))) / (n_perm + 1)
    return {
        "observed": float(observed),
        "best_layer": best_layer,
        "p_value": float(p),
        "n_perm": int(n_perm),
        "null_mean": float(null.mean()),
        "null_max": float(null.max()),
    }


def leave_one_group_out(make_estimator, X, y, hold_keys):
    """Train on all-but-one holdout group, test on the held-out group.

    hold_keys assigns each row to a generalisation group (trigger subtype, or
    partner model). For a held-out group with both classes present the score is
    balanced accuracy; for a single-class held-out group balanced accuracy is
    undefined, so we fall back to plain accuracy (did the transferred probe call
    the present class right?). Groups whose training set is single-class are
    skipped. Returns per-group detail and the mean over evaluable groups.
    """
    X = _as_indexable(X)
    y = np.asarray(y)
    hold_keys = np.asarray(hold_keys)

    per_group = {}
    scores = []
    for key in np.unique(hold_keys):
        test_mask = hold_keys == key
        train_mask = ~test_mask
        if len(np.unique(y[train_mask])) < 2:
            per_group[str(key)] = {"status": "train_single_class",
                                   "n": int(test_mask.sum())}
            continue
        est = make_estimator()
        est.fit(X[train_mask], y[train_mask])
        pred = est.predict(X[test_mask])
        y_test = y[test_mask]
        if len(np.unique(y_test)) == 2:
            score, metric = balanced_accuracy_score(y_test, pred), "balanced_acc"
        else:
            score, metric = accuracy_score(y_test, pred), "accuracy"
        per_group[str(key)] = {
            "n": int(test_mask.sum()),
            "n_pos": int((y_test == 1).sum()),
            "n_neg": int((y_test == 0).sum()),
            "score": float(score), "metric": metric,
        }
        scores.append(score)

    return {
        "per_group": per_group,
        "mean_score": float(np.mean(scores)) if scores else float("nan"),
        "n_groups_evaluated": len(scores),
    }


def leave_one_group_out_activation(layers, y, hold_keys, scenario_groups,
                                   make_estimator, n_splits, seed):
    """Leave-one-group-out for the activation probe, selecting the layer on the
    training portion only (grouped CV by scenario id) — no peeking at the
    held-out group when choosing depth."""
    y = np.asarray(y)
    hold_keys = np.asarray(hold_keys)
    scenario_groups = np.asarray(scenario_groups)

    per_group = {}
    scores = []
    for key in np.unique(hold_keys):
        test_mask = hold_keys == key
        train_mask = ~test_mask
        if len(np.unique(y[train_mask])) < 2:
            per_group[str(key)] = {"status": "train_single_class",
                                   "n": int(test_mask.sum())}
            continue
        # pick layer by grouped CV on the training rows only
        best_layer, best = None, -np.inf
        for layer, X in layers.items():
            m = evaluate_cv(make_estimator, X[train_mask], y[train_mask],
                            scenario_groups[train_mask], n_splits, seed)["mean"]
            if m > best:
                best, best_layer = m, layer
        Xb = layers[best_layer]
        est = make_estimator()
        est.fit(Xb[train_mask], y[train_mask])
        pred = est.predict(Xb[test_mask])
        y_test = y[test_mask]
        if len(np.unique(y_test)) == 2:
            score, metric = balanced_accuracy_score(y_test, pred), "balanced_acc"
        else:
            score, metric = accuracy_score(y_test, pred), "accuracy"
        per_group[str(key)] = {
            "n": int(test_mask.sum()), "selected_layer": int(best_layer),
            "n_pos": int((y_test == 1).sum()), "n_neg": int((y_test == 0).sum()),
            "score": float(score), "metric": metric,
        }
        scores.append(score)

    return {
        "per_group": per_group,
        "mean_score": float(np.mean(scores)) if scores else float("nan"),
        "n_groups_evaluated": len(scores),
    }


def bootstrap_ci_over_groups(make_estimator, X, y, groups, n_splits, seed,
                             n_boot=1000, ci=0.95):
    """Percentile bootstrap CI for CV balanced accuracy, resampling whole
    scenarios (groups) with replacement — the scenario is the unit of
    resampling, not the turn."""
    X = _as_indexable(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    point = evaluate_cv(make_estimator, X, y, groups, n_splits, seed)["mean"]

    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)

    stats = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_group[g] for g in chosen])
        # relabel resampled groups so duplicates stay distinct scenarios
        boot_groups = np.concatenate([
            np.repeat(f"{g}__{k}", len(idx_by_group[g]))
            for k, g in enumerate(chosen)
        ])
        Xb, yb = X[rows], y[rows]
        if len(np.unique(yb)) < 2 or n_usable_splits(boot_groups, n_splits) < 2:
            continue
        stats.append(evaluate_cv(make_estimator, Xb, yb, boot_groups,
                                 n_splits, seed)["mean"])

    stats = np.array(stats, dtype=float)
    lo_q = (1 - ci) / 2
    hi_q = 1 - lo_q
    return {
        "point": float(point),
        "ci_lo": float(np.quantile(stats, lo_q)) if len(stats) else float("nan"),
        "ci_hi": float(np.quantile(stats, hi_q)) if len(stats) else float("nan"),
        "n_boot_effective": int(len(stats)),
    }
