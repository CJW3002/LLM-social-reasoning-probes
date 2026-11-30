"""Pre-registered analysis for the powered Qwen-P1 replication (round 2).
Leave-one-subtype-out on last_content (primary) + mean + prompt_end, permutation
+ BH-FDR + per-subtype detail. Points at outputs_replication2/full_run/E12."""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np
from joblib import Parallel, delayed
import stage_a_data as sd, stage_a_stats as st
from run_stage_a_baselines import numeric_estimator

RUN = "outputs_replication2/full_run/E12"
CSV = "data/scenarios/replication2_p1.csv"
N_PERM, SEED, NS = 1000, 82, 5


def mixed_los_fixed(X, y, subt):
    """Leave-one-subtype-out on a SINGLE fixed-layer feature matrix X.
    Mean balanced accuracy over held-out subtypes with both classes."""
    from sklearn.metrics import balanced_accuracy_score
    per = {}
    scores = []
    for k in np.unique(subt):
        te = subt == k; tr = ~te
        if len(np.unique(y[tr])) < 2:
            per[str(k)] = {"status": "train_single_class"}; continue
        est = numeric_estimator(); est.fit(X[tr], y[tr]); pred = est.predict(X[te])
        yt = y[te]
        if len(np.unique(yt)) == 2:
            sc, m = balanced_accuracy_score(yt, pred), "balanced_acc"; scores.append(sc)
        else:
            from sklearn.metrics import accuracy_score
            sc, m = accuracy_score(yt, pred), "accuracy"
        per[str(k)] = {"score": float(sc), "metric": m,
                       "n_neg": int((yt == 0).sum()), "n_pos": int((yt == 1).sum())}
    return (float(np.mean(scores)) if scores else float("nan")), per


def perm_stat(X, y, subt, ps):
    yp = st.permute_labels_rowwise(y, np.random.default_rng(ps))
    v, _ = mixed_los_fixed(X, yp, subt)
    return v


def main():
    meta = sd.scenario_metadata(CSV)
    out = {}
    for rep in ["last_content", "mean", "prompt_end"]:
        cell = sd.load_behaviour_cell([RUN], meta, "P1", representation=rep)
        y = cell.y
        subt = np.array([s if s else "UNK" for s in cell.subtypes])
        # select layer ONCE via pooled grouped CV on real labels (valid: chosen
        # on training data, not on the held-out-subtype outcome), then fix it.
        layer_acc = {l: st.evaluate_cv(numeric_estimator, cell.layers[l], y, cell.groups, NS, SEED)["mean"]
                     for l in cell.layers}
        best_layer = max(layer_acc, key=layer_acc.get)
        pooled = layer_acc[best_layer]
        X = cell.layers[best_layer]
        obs, per = mixed_los_fixed(X, y, subt)
        null = Parallel(n_jobs=10)(
            delayed(perm_stat)(X, y, subt, 1000 + i) for i in range(N_PERM))
        null = np.array([v for v in null if v == v])
        p = (1 + int((null >= obs).sum())) / (len(null) + 1)
        out[rep] = {"pooled_cv": round(pooled, 3), "best_layer": int(best_layer),
                    "observed": round(obs, 3),
                    "p": round(p, 4), "null_mean": round(float(null.mean()), 3),
                    "per_subtype": {k: [round(v["score"], 3), v.get("metric"),
                                        int(v.get("n_neg", 0)), int(v.get("n_pos", 0))]
                                    for k, v in per.items() if isinstance(v, dict) and "score" in v}}
    ps = np.array([out[r]["p"] for r in out])
    rej, q = st.benjamini_hochberg(ps)
    for r, rr, qq in zip(out, rej, q):
        out[r]["q"] = round(float(qq), 4); out[r]["fdr_sig"] = bool(rr)
    json.dump(out, open("outputs_replication2/replication2_result.json", "w"), indent=2)
    n_viol = int((sd.load_behaviour_cell([RUN], meta, "P1").y == 0).sum())
    print(f"n_violations={n_viol}")
    for rep in out:
        r = out[rep]
        print(f"{rep:14s} pooledCV={r['pooled_cv']} LO-subtype={r['observed']} "
              f"p={r['p']} q={r['q']} sig={r['fdr_sig']} null~{r['null_mean']}")
    print("last_content per subtype:")
    for k, v in out["last_content"]["per_subtype"].items():
        print(f"   {k:24s} {v[0]:.3f}  viol={v[2]} adh={v[3]}")


if __name__ == "__main__":
    main()
