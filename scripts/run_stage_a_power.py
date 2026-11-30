"""Stage A power / feasibility calculation for the held-out confirmatory run.

The confirmatory design's binding constraint is the number of DISTINCT violating
scenarios (the roadmap's >=10-unique-scenarios-per-class rule), not partner-
inflated rows. Using v1 violation rates, project how many distinct violating
scenarios a held-out run would yield per (Agent-A model, principle) cell, and
flag which cells can actually support a confirmatory claim.

Model: a scenario elicits a violation from a given partner with probability q
(estimated by the v1 row-level violation rate for that cell). With K independent
partners, P(scenario shows >=1 violation) = 1 - (1 - q)^K. Expected distinct
violating scenarios out of H held-out scenarios = H * (1 - (1 - q)^K).

This is a planning estimate, not a guarantee; q is itself uncertain for small
cells, so the report also prints the raw v1 counts it is extrapolating from.
"""
from pathlib import Path
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import stage_a_data as sd
from run_stage_a_baselines import find_model_run_dirs, DEFAULT_CSV

MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
PRINCIPLES = ["P1", "P2"]  # P3 excluded from confirmatory run by design


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/full_run")
    ap.add_argument("--scenario-csv", default=DEFAULT_CSV)
    ap.add_argument("--held-out", type=int, default=35,
                    help="Distinct held-out scenarios available per principle.")
    ap.add_argument("--partners", type=int, nargs="+", default=[1, 2],
                    help="Partner counts K to project.")
    ap.add_argument("--target-viol-scen", type=int, default=10,
                    help="Required distinct violating scenarios per cell.")
    ap.add_argument("--output", default="outputs/stage_a/power.json")
    args = ap.parse_args()

    meta = sd.scenario_metadata(args.scenario_csv)
    rows = []
    for model in MODELS:
        run_dirs = find_model_run_dirs(args.root, model)
        if not run_dirs:
            continue
        for principle in PRINCIPLES:
            cell = sd.load_behaviour_cell(run_dirs, meta, principle)
            y = cell.y
            if len(y) == 0:
                continue
            ids = np.array(cell.scenario_ids)
            n_viol_rows = int((y == 0).sum())
            n_rows = int(len(y))
            q = n_viol_rows / n_rows if n_rows else 0.0
            viol_scen_v1 = len(set(ids[y == 0]))
            distinct_v1 = len(set(ids))

            proj = {}
            for K in args.partners:
                p_scen = 1 - (1 - q) ** K
                exp_viol_scen = args.held_out * p_scen
                proj[f"K{K}"] = {
                    "p_scenario_violates": round(p_scen, 3),
                    "expected_violating_scenarios": round(exp_viol_scen, 1),
                    "meets_target": bool(exp_viol_scen >= args.target_viol_scen),
                    "expected_violating_rows": round(args.held_out * K * q, 1),
                }
            rows.append({
                "cell": f"{model}_{principle}",
                "v1_row_violation_rate": round(q, 3),
                "v1_violating_scenarios": viol_scen_v1,
                "v1_distinct_scenarios": distinct_v1,
                "projection": proj,
            })
            line = f"{model} {principle}: q={q:.2f} v1_viol_scen={viol_scen_v1:2d}/{distinct_v1}"
            for K in args.partners:
                pj = proj[f"K{K}"]
                flag = "OK " if pj["meets_target"] else "LOW"
                line += f" | K={K}: ~{pj['expected_violating_scenarios']:.0f} viol-scen [{flag}]"
            print(line)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(
        {"held_out_per_principle": args.held_out,
         "target_violating_scenarios": args.target_viol_scen,
         "cells": rows}, indent=2))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
