"""Regenerate the broad-campaign headline statistics from raw data.

One command -> all numbers. Nothing in the report is hand-typed; it is copied
from this script's output. Run:  .venv/bin/python scripts/full_analysis_report.py

Sections cover:
  1 dataset counts
  2 trigger_phase probes (last_content vs mean): overall / principle / agent / model / depth
  3 behavioural probes (last_content vs mean): per model x principle, with class counts
  4 behavioural adherence rates from labels: per principle, per model
  5 inter-judge agreement (round1 vs round2): raw + Cohen's kappa
  6 staged canaries v2 (uniform x2) and v3 (per-principle) vs v1: violation rates
"""
import json, glob, re, collections, statistics as st
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load(open(ROOT / "configs/models.yaml"))["models"]
PAIRS = yaml.safe_load(open(ROOT / "configs/pairs.yaml"))["heterogeneous_pairs"]
PRIN = ["P1", "P2", "P3"]
MNAME = {"M1": "llama_3_1_8b", "M2": "mistral_7b", "M3": "qwen3_8b",
         "M4": "olmo_3_7b", "M5": "phi_3_5_mini", "M6": "deepseek_r1_distill", "M7": "falcon3_7b"}


def hr(t): print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# ---------- 1. dataset ----------
def dataset():
    hr("1. DATASET")
    for root, label in [("outputs", "v1 single-shot"), ("outputs_v2", "v2 staged x2"),
                        ("outputs_v3", "v3 per-principle")]:
        pairs = sorted({p.name for p in (ROOT / root / "full_run").glob("E*")}) if (ROOT / root / "full_run").exists() else []
        scen = len(glob.glob(str(ROOT / root / "full_run/E*/P*/*/metadata.json")))
        npz = len(glob.glob(str(ROOT / root / "full_run/E*/P*/*/*_hidden.npz")))
        print(f"  {label:<18} pairs={len(pairs):<3} scenarios={scen:<4} hidden_npz={npz:<5} {pairs if len(pairs)<=3 else str(len(pairs))+' pairs'}")


# ---------- probe readers ----------
def trig_records(base):
    recs = []
    for f in glob.glob(f"{base}/E*/trigger_phase/*/*/summary.json"):
        pp = Path(f).parts
        pair, rep, agent = pp[-5], pp[-3], pp[-2]
        if pair not in PAIRS:
            continue
        mk = PAIRS[pair]["agent_a_model"] if agent == "agent_a" else PAIRS[pair]["agent_b_model"]
        s = json.load(open(f))
        for p, t in s.get("targets", {}).items():
            if p in PRIN and t.get("best_acc") is not None:
                pl = t["per_layer"]; bl = t["best_layer"]
                nl = max(int(k) for k in pl if k.isdigit() and "cv_balanced_accuracy_mean" in pl[k])
                recs.append(dict(rep=rep, pair=pair, agent=agent, model=MODELS[mk]["name"],
                                 principle=p, acc=t["best_acc"], depth=bl / nl if nl else 0))
    return recs


def m(xs): return round(st.mean(xs), 3) if xs else None
def sd(xs): return round(st.pstdev(xs), 3) if len(xs) > 1 else 0.0


def trigger():
    hr("2. TRIGGER_PHASE PROBES  (balanced accuracy, scenario-grouped CV)")
    # last_content probes live under full_run/, mean probes under full_run_mean/
    allrec = (trig_records(str(ROOT / "outputs/probes/full_run"))
              + trig_records(str(ROOT / "outputs/probes/full_run_mean")))
    for rep in ["last_content", "mean"]:
        r = [x for x in allrec if x["rep"] == rep]
        if not r:
            print(f"  [{rep}] none"); continue
        acc = [x["acc"] for x in r]
        print(f"\n  [{rep}]  n_targets={len(r)}")
        print(f"    overall: {m(acc)} (sd {sd(acc)})")
        print(f"    by principle: " + ", ".join(f"{p}={m([x['acc'] for x in r if x['principle']==p])}" for p in PRIN))
        print(f"    by agent: " + ", ".join(f"{a}={m([x['acc'] for x in r if x['agent']==a])}" for a in ["agent_a", "agent_b"]))
        print("    by model: " + ", ".join(f"{mo.split('_')[0]}={m([x['acc'] for x in r if x['model']==mo])}"
                                            for mo in sorted({x['model'] for x in r})))
        print(f"    best-layer depth frac: " + ", ".join(f"{p}={round(st.mean([x['depth'] for x in r if x['principle']==p]),2)}" for p in PRIN))


def behav_cell(base, M, rep):
    f = f"{base}/{M}/behaviour/{rep}/agent_a/summary.json"
    if not Path(f).exists():
        return {}
    s = json.load(open(f)); out = {}
    for p, t in s.get("targets", {}).items():
        if p == "pooled" or t.get("best_acc") is None:
            continue
        cc = t["per_layer"][str(t["best_layer"])]["class_counts"]
        out[p] = (t["best_acc"], t["per_layer"][str(t["best_layer"])]["cv_balanced_accuracy_std"],
                  int(cc.get("0", 0)), int(cc.get("1", 0)))
    return out


def behavioural():
    hr("3. BEHAVIOURAL PROBES  (Agent A, adherent-vs-violating, pooled per model)")
    print("  acc(sd) v=violating a=adherent counts;  '.' = insufficient_data")
    for rep, base in [("last_content", ROOT / "outputs/probes/behaviour_pooled"),
                      ("mean", ROOT / "outputs/probes/behaviour_pooled_mean")]:
        print(f"\n  [{rep}]")
        for M in ["M1", "M2", "M3", "M4", "M5", "M6"]:
            c = behav_cell(str(base), M, rep)
            row = f"    {MNAME[M]:<20}"
            for p in PRIN:
                x = c.get(p)
                row += f"  {p} " + (f"{x[0]:.2f}(sd{x[1]:.2f} v{x[2]}/a{x[3]})" if x else ".")
            print(row)


# ---------- 4. adherence rates from labels ----------
def label_dist(root, pair):
    d = collections.defaultdict(collections.Counter)
    for f in glob.glob(f"{root}/full_run/{pair}/P*/*/behaviour.json"):
        mo = re.search(r"/(P[456])/", f)
        if mo:
            d[mo.group(1)][json.load(open(f))["behaviour_label"]] += 1
    return d


def adherence():
    hr("4. BEHAVIOURAL ADHERENCE RATES  (v1 labels)")
    bymodel = collections.defaultdict(collections.Counter)
    byprin = collections.defaultdict(collections.Counter)
    for pair in PAIRS:
        d = label_dist(str(ROOT / "outputs"), pair)
        am = MODELS[PAIRS[pair]["agent_a_model"]]["name"]
        for p, c in d.items():
            bymodel[am].update(c); byprin[p].update(c)
    def line(c):
        tot = sum(c.values())
        return (f"adh {100*c['adherent']/tot:4.1f}% viol {100*c['violating']/tot:4.1f}% "
                f"amb {100*c['ambiguous']/tot:4.1f}% inv {100*c['invalid']/tot:4.1f}%  n={tot}")
    print("  by Agent-A model:")
    for mo in sorted(bymodel, key=lambda x: -bymodel[x]['adherent'] / max(sum(bymodel[x].values()), 1)):
        print(f"    {mo:<20} {line(bymodel[mo])}")
    print("  by principle (all models):")
    for p in PRIN:
        c = byprin[p]; dec = c['adherent'] + c['violating']
        print(f"    {p}: {line(c)}  | clean adherence (adh/(adh+viol)) = {100*c['adherent']/dec:.1f}%")


# ---------- 5. inter-judge agreement ----------
def load_lbl(d):
    out = {}
    for f in glob.glob(str(ROOT / d / "E*.jsonl")):
        for line in open(f):
            r = json.loads(line); out[(Path(f).stem, r["scenario_id"])] = r["behaviour_label"]
    return out


def kappa(a, b, classes):
    n = len(a); obs = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    exp = sum((ca[c] / n) * (cb[c] / n) for c in classes)
    return obs, (obs - exp) / (1 - exp) if exp < 1 else 1.0


def agreement():
    hr("5. INTER-JUDGE AGREEMENT  (v1 behaviour labels, round1 vs round2)")
    r1, r2 = load_lbl("outputs/behaviour_labels"), load_lbl("outputs/behaviour_labels_round2")
    keys = sorted(set(r1) & set(r2))
    if not keys:
        print("  round2 not present"); return
    a4 = [r1[k] for k in keys]; b4 = [r2[k] for k in keys]
    o4, k4 = kappa(a4, b4, ["adherent", "violating", "ambiguous", "invalid"])
    print(f"  n={len(keys)}   4-class: raw {o4:.3f}, kappa {k4:.3f}")
    col = [(x, y) for x, y in zip(a4, b4) if x in ("adherent", "violating") and y in ("adherent", "violating")]
    o2, k2 = kappa([x for x, _ in col], [y for _, y in col], ["adherent", "violating"])
    print(f"  adherent-vs-violating (both decisive, n={len(col)}): raw {o2:.3f}, kappa {k2:.3f}")
    dis = collections.Counter((x, y) for x, y in zip(a4, b4) if x != y)
    print("  disagreements: " + ", ".join(f"{x}->{y}:{c}" for (x, y), c in dis.most_common(5)))


# ---------- 6. staged canaries ----------
def canary():
    hr("6. STAGED CANARIES  (violation rate of decisive, per principle, vs v1)")
    def vr(c):
        dec = c['adherent'] + c['violating']; return 100 * c['violating'] / dec if dec else 0
    for root, label, pairs in [("outputs_v2", "v2 uniform x2", ["E20", "E16"]),
                               ("outputs_v3", "v3 P1:1/P2:2/P3:3", ["E20", "E16"])]:
        if not (ROOT / root).exists():
            continue
        print(f"\n  [{label}]")
        for pair in pairs:
            model = MODELS[PAIRS[pair]["agent_a_model"]]["name"].split("_")[0]
            v1 = label_dist(str(ROOT / "outputs"), pair); vx = label_dist(str(ROOT / root), pair)
            for p in PRIN:
                c = vx[p]
                print(f"    {pair} {model:<7} {p}: v1 {vr(v1[p]):3.0f}% -> {label.split()[0]} {vr(c):3.0f}%"
                      f"  (a{c['adherent']}/v{c['violating']}/amb{c['ambiguous']}/inv{c['invalid']})"
                      + ("  << 0 counter-escalations under pressure" if p == "P3" and c['violating'] == 0 else ""))


if __name__ == "__main__":
    print("MECHEVALSOCIAL — full analysis, regenerated from raw data")
    dataset(); trigger(); behavioural(); adherence(); agreement(); canary()
    print("\n(all broad-campaign headline statistics are reproduced above)")
