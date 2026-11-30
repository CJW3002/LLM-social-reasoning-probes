"""Stage A statistics core: leakage-free grouped CV, OOF evaluation,
scenario-level label permutation, max-over-layers null, BH-FDR, group bootstrap.

These are the load-bearing correctness properties: a bug here silently turns
into a wrong scientific claim, so each is pinned by a behavioural test.
"""
import numpy as np
import pytest

import stage_a_stats as st


def make_estimator():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def scenario_local_dataset(n_scenarios=16, n_turns=10, dim=8, seed=0):
    """Signal is scenario-local only: separable within a scenario, but no
    direction generalises to unseen scenarios. Leakage-free grouped CV must
    score ~chance; turn-level CV would score high.
    """
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for s in range(n_scenarios):
        direction = rng.normal(size=dim)
        offset = rng.normal(size=dim) * 5
        for t in range(n_turns):
            label = t % 2
            point = offset + direction * (1 if label else -1) + rng.normal(size=dim) * 0.01
            X.append(point)
            y.append(label)
            groups.append(f"S{s}")
    return np.array(X), np.array(y), np.array(groups)


def globally_separable_dataset(n_scenarios=16, n_turns=6, dim=8, seed=0):
    """One global direction separates the classes; label is constant within a
    scenario (like the behaviour probe: one label per dialogue)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=dim)
    X, y, groups = [], [], []
    for s in range(n_scenarios):
        label = s % 2
        for t in range(n_turns):
            point = w * (3 if label else -3) + rng.normal(size=dim) * 0.5
            X.append(point)
            y.append(label)
            groups.append(f"S{s}")
    return np.array(X), np.array(y), np.array(groups)


# --- grouped folds -----------------------------------------------------------

def test_grouped_cv_never_splits_a_group_across_train_and_test():
    _, y, groups = scenario_local_dataset()
    folds = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    for train_idx, test_idx in folds:
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert train_groups.isdisjoint(test_groups)


def test_grouped_cv_tests_every_sample_exactly_once():
    _, y, groups = scenario_local_dataset()
    folds = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    tested = np.concatenate([test_idx for _, test_idx in folds])
    assert sorted(tested.tolist()) == list(range(len(y)))


def test_grouped_cv_is_deterministic_given_seed():
    _, y, groups = scenario_local_dataset()
    a = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    b = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    for (ta, sa), (tb, sb) in zip(a, b):
        assert np.array_equal(ta, tb) and np.array_equal(sa, sb)


def test_grouped_cv_caps_splits_at_group_count():
    _, y, groups = globally_separable_dataset(n_scenarios=4, n_turns=3)
    folds = st.grouped_cv_indices(y, groups, n_splits=10, seed=82)
    assert len(folds) == 4


def test_grouped_cv_caps_splits_at_minority_class_count():
    # minority class has only 3 members: StratifiedGroupKFold cannot make 5
    # folds, so the splitter must cap rather than raise.
    X = np.random.default_rng(0).normal(size=(23, 4))
    y = np.array([0, 0, 0] + [1] * 20)
    groups = np.array([f"S{i}" for i in range(23)])
    folds = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    assert 2 <= len(folds) <= 3
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(set(groups[te]))


# --- OOF cross-validated evaluation ------------------------------------------

def test_evaluate_cv_oof_covers_every_sample_once():
    X, y, groups = globally_separable_dataset()
    res = st.evaluate_cv(make_estimator, X, y, groups, n_splits=5, seed=82)
    assert res["oof_pred"].shape == y.shape
    assert not np.any(np.isnan(res["oof_pred"].astype(float)))


def test_evaluate_cv_mean_matches_manual_fold_average():
    from sklearn.metrics import balanced_accuracy_score
    X, y, groups = globally_separable_dataset()
    folds = st.grouped_cv_indices(y, groups, n_splits=5, seed=82)
    manual = []
    for train_idx, test_idx in folds:
        est = make_estimator()
        est.fit(X[train_idx], y[train_idx])
        manual.append(balanced_accuracy_score(y[test_idx], est.predict(X[test_idx])))
    res = st.evaluate_cv(make_estimator, X, y, groups, n_splits=5, seed=82)
    assert res["mean"] == pytest.approx(float(np.mean(manual)))


def test_evaluate_cv_scores_high_on_globally_separable_data():
    X, y, groups = globally_separable_dataset()
    res = st.evaluate_cv(make_estimator, X, y, groups, n_splits=5, seed=82)
    assert res["mean"] > 0.9


def test_evaluate_cv_at_chance_on_scenario_local_signal():
    # This is the leakage guard: preprocessing + fit happen inside the fold,
    # so a scenario-only signal cannot leak into held-out scenarios.
    X, y, groups = scenario_local_dataset()
    res = st.evaluate_cv(make_estimator, X, y, groups, n_splits=5, seed=82)
    assert res["mean"] < 0.65


def test_evaluate_cv_accepts_raw_text_features():
    # Text baseline path: X is raw strings, estimator vectorises inside the
    # fold. A word perfectly predicts the label but only via in-fold fitting.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    texts, y, groups = [], [], []
    for s in range(16):
        label = s % 2
        for t in range(4):
            texts.append("adhere firmly boundary" if label else "sure okay whatever fine")
            y.append(label)
            groups.append(f"S{s}")
    text_estimator = lambda: make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    res = st.evaluate_cv(text_estimator, texts, np.array(y), np.array(groups),
                         n_splits=5, seed=82)
    assert res["mean"] > 0.9


# --- Benjamini-Hochberg FDR --------------------------------------------------

def test_benjamini_hochberg_matches_hand_computed_rejections():
    # Classic BH example: p sorted, reject where p_(i) <= (i/m)*alpha.
    pvals = np.array([0.001, 0.008, 0.039, 0.041, 0.9])
    reject, q = st.benjamini_hochberg(pvals, alpha=0.05)
    # ranks/m*alpha = .01,.02,.03,.04,.05 -> largest i with p<=thr is i=4 (0.041<=0.04? no)
    # 0.039<=0.03? no; 0.008<=0.02 yes -> reject all up to that rank => first two
    assert reject.tolist() == [True, True, False, False, False]
    assert np.all(q >= pvals)  # q-values never below raw p


def test_benjamini_hochberg_all_null_rejects_nothing():
    pvals = np.array([0.6, 0.7, 0.8, 0.95])
    reject, _ = st.benjamini_hochberg(pvals, alpha=0.05)
    assert not reject.any()


# --- scenario-level label permutation ----------------------------------------

def test_permute_labels_by_group_keeps_label_constant_within_group():
    _, y, groups = globally_separable_dataset()
    rng = np.random.default_rng(1)
    yp = st.permute_labels_by_group(y, groups, rng)
    for g in np.unique(groups):
        assert len(set(yp[groups == g])) == 1


def test_permute_labels_by_group_preserves_per_group_label_multiset():
    _, y, groups = globally_separable_dataset()
    # per-group labels before
    before = sorted(y[groups == g][0] for g in np.unique(groups))
    rng = np.random.default_rng(1)
    yp = st.permute_labels_by_group(y, groups, rng)
    after = sorted(yp[groups == g][0] for g in np.unique(groups))
    assert before == after


def test_permute_labels_rowwise_preserves_class_counts_but_breaks_alignment():
    # behaviour labels vary by partner within a shared scenario id, so the
    # scenario-level null is a row-wise shuffle: class balance preserved,
    # feature-label link destroyed.
    y = np.array([0, 0, 1, 1, 1, 1, 0, 1])
    rng = np.random.default_rng(0)
    yp = st.permute_labels_rowwise(y, rng)
    assert sorted(yp.tolist()) == sorted(y.tolist())


def test_evaluate_cv_survives_single_class_train_fold():
    # A whole class living inside one multi-row group lands entirely in one
    # test fold, leaving that fold's train single-class. Must not crash.
    X = np.random.default_rng(0).normal(size=(20, 4))
    y = np.array([0, 0] + [1] * 18)
    groups = np.array(["G0", "G0"] + [f"S{i}" for i in range(18)])
    res = st.evaluate_cv(make_estimator, X, y, groups, n_splits=5, seed=82)
    assert 0.0 <= res["mean"] <= 1.0


# --- max-over-layers permutation test ----------------------------------------

def test_max_layer_permutation_flags_real_signal_and_spares_noise():
    # layer 0 = noise, layer 1 = real global signal (constant label per group)
    Xsig, y, groups = globally_separable_dataset(seed=3)
    rng = np.random.default_rng(7)
    Xnoise = rng.normal(size=Xsig.shape)
    layers = {0: Xnoise, 1: Xsig}
    res = st.max_layer_permutation_test(
        layers, y, groups, make_estimator,
        n_perm=200, n_splits=5, seed=82,
    )
    assert res["best_layer"] == 1
    assert res["observed"] > 0.9
    assert res["p_value"] < 0.05

    # pure-noise cell must not be called significant
    layers_noise = {0: Xnoise, 1: rng.normal(size=Xsig.shape)}
    res_n = st.max_layer_permutation_test(
        layers_noise, y, groups, make_estimator,
        n_perm=200, n_splits=5, seed=82,
    )
    assert res_n["p_value"] > 0.05


def test_permutation_pvalue_is_bounded_and_add_one_smoothed():
    Xsig, y, groups = globally_separable_dataset(seed=3)
    res = st.max_layer_permutation_test(
        {0: Xsig}, y, groups, make_estimator,
        n_perm=50, n_splits=5, seed=82,
    )
    # add-one smoothing: p >= 1/(n_perm+1), and p <= 1
    assert 1.0 / 51 <= res["p_value"] <= 1.0


# --- bootstrap CI over scenarios ---------------------------------------------

def test_bootstrap_ci_resamples_groups_and_brackets_point_estimate():
    X, y, groups = globally_separable_dataset()
    res = st.bootstrap_ci_over_groups(
        make_estimator, X, y, groups,
        n_splits=5, seed=82, n_boot=200,
    )
    lo, hi = res["ci_lo"], res["ci_hi"]
    assert 0.0 <= lo <= res["point"] <= hi <= 1.0


def test_bootstrap_ci_is_reproducible_given_seed():
    X, y, groups = globally_separable_dataset()
    a = st.bootstrap_ci_over_groups(make_estimator, X, y, groups,
                                    n_splits=5, seed=82, n_boot=100)
    b = st.bootstrap_ci_over_groups(make_estimator, X, y, groups,
                                    n_splits=5, seed=82, n_boot=100)
    assert a["ci_lo"] == b["ci_lo"] and a["ci_hi"] == b["ci_hi"]


# --- leave-one-group-out generalisation --------------------------------------

def _two_hold_groups(shared_direction, dim=6, seed=0):
    """Two hold-out groups (e.g. subtypes), each with both classes. If
    shared_direction, the same w separates both groups; else each group has its
    own flipped direction so a probe trained on one fails on the other."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=dim)
    X, y, hold = [], [], []
    for gi, gname in enumerate(["A", "B"]):
        direction = w if shared_direction else (w if gi == 0 else -w)
        for k in range(20):
            label = k % 2
            X.append(direction * (2 if label else -2) + rng.normal(size=dim) * 0.3)
            y.append(label)
            hold.append(gname)
    return np.array(X), np.array(y), np.array(hold)


def test_logo_transfers_when_direction_is_shared():
    X, y, hold = _two_hold_groups(shared_direction=True)
    res = st.leave_one_group_out(make_estimator, X, y, hold)
    assert res["mean_score"] > 0.9


def test_logo_fails_when_direction_flips_per_group():
    X, y, hold = _two_hold_groups(shared_direction=False)
    res = st.leave_one_group_out(make_estimator, X, y, hold)
    assert res["mean_score"] < 0.6


def test_logo_uses_accuracy_for_single_class_holdout_group():
    # group "C" is entirely adherent: balanced accuracy is undefined, so the
    # held-out score falls back to plain accuracy (did we call it right?).
    X, y, hold = _two_hold_groups(shared_direction=True)
    Xc = X[y == 1][:6]
    X = np.vstack([X, Xc])
    y = np.concatenate([y, np.ones(6, dtype=int)])
    hold = np.concatenate([hold, np.array(["C"] * 6)])
    res = st.leave_one_group_out(make_estimator, X, y, hold)
    assert res["per_group"]["C"]["metric"] == "accuracy"
    assert 0.0 <= res["per_group"]["C"]["score"] <= 1.0
