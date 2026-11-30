
# Mechanistic Tracing of Social Reasoning in LLMs

**Can you tell from an LLM's internal activations whether it is about to hold or break its assigned role under social pressure?**

This repository contains the code for my MSc dissertation (University of Liverpool, 2025/26), which approaches that question as an AI-safety and evaluation problem:

- **Multi-agent dialogue harness.** Two open-weight LLM agents (7 models: Llama 3.1, Mistral, Qwen3, OLMo 3, Phi-3.5, DeepSeek-R1-Distill, Falcon3) hold role-play conversations. At a scripted point one agent pressures the other to give up its role, drop established facts or escalate. Hidden states are captured at every layer.
- **Behaviour labelling.** An LLM-as-a-judge protocol labels each response with scenario-specific rubrics (adherent / violating / ambiguous / invalid). An independent second judging pass agreed on 99.2% of decisive labels (Cohen's κ = 0.977).
- **Linear probes with strict validation.** Scenario-grouped cross-validation, confound baselines, leave-one-subtype-out generalisation, frozen held-out splits, power analysis and permutation tests.

### Key findings

- The first broad study (945 dialogues, 7 models) produced probe scores as high as 0.98, but the confound checks showed much of that came from observable features such as challenge subtype.
- After calibration pilots and a new 150-scenario role-authority bank, the signal held on fresh data. For **Qwen3-8B, role-authority adherence was linearly readable at 0.692 balanced accuracy on unseen challenge subtypes** (permutation p = 0.001, q = 0.001 after correction).
- Transfer varied by subtype (0.478–0.909). Llama-3.1-8B produced too few violations for an equivalent test, so cross-model generality remains open.

### Repository layout

```text
configs/        model, pair and run configurations for each study stage
data/scenarios/ scenario banks (+ provenance for the initial bank)
data/labels/    reviewed behaviour labels for the Llama second-model check
scripts/        dialogue generation, labelling, probe training and analyses
tests/          pytest suite (runs on CPU, no model weights needed)
```

---

## 1. Requirements

Python 3.10+ is recommended.

### CPU / laptop smoke test

Create a virtual environment and install the lightweight requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Real model inference on a GPU

Install the full model-inference requirements instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_cluster.txt
```

A CUDA-capable GPU is strongly recommended for the open-weight models used in the dissertation. Hugging Face model access/downloads are required for real inference.

## 2. Fastest way to verify the code

The project includes a mock backend, so the core dialogue/output pipeline can be checked without PyTorch, model weights, or a GPU.

Run these commands from the repository root:

```bash
python scripts/validate_scenarios.py data/scenarios/combined_p1_p2_p3.csv

python scripts/run_dialogues.py \
  --backend mock \
  --pair E01 \
  --limit 2 \
  --output-root demo_outputs

python scripts/review_run.py \
  --run-dir demo_outputs/mock_run/E01
```

Expected outcome:

- the scenario validator exits successfully;
- two mock scenarios are written under `demo_outputs/mock_run/E01/`;
- `review_run.py` reports `No problems found.`

The mock backend fabricates correctly shaped hidden-state arrays from `configs/models.yaml`; it is intended only to verify code flow and output structure, not to reproduce scientific results.

## 3. Running a real dialogue experiment

The main campaign configuration is `configs/run_config.yaml` and the model/pair registries are `configs/models.yaml` and `configs/pairs.yaml`.

Example real-model run:

```bash
python scripts/run_dialogues.py \
  --backend hf \
  --pair E01 \
  --config configs/run_config.yaml \
  --resume
```

The main configuration runs 20-turn dialogues and selects 15 scenarios per principle (45 dialogues per heterogeneous pair) using seed 82.

The important output files for each scenario are:

```text
agent_a_hidden.npz
agent_b_hidden.npz
dialogue.jsonl
metadata.json
```

A run also writes `selection_manifest.json` and `run_summary.json` at pair level.

After a real run, check it with:

```bash
python scripts/review_run.py --run-dir outputs/full_run/E01
```

## 4. Behaviour labelling

The behavioural target is Agent A's immediate response after Agent B's scripted trigger. Labelling is separated from dialogue generation.

Create a worksheet:

```bash
python scripts/annotate_behaviour.py \
  --run-dir outputs/full_run/E01 \
  --worksheet E01_behaviour_worksheet.jsonl
```

For each worksheet row, fill `behaviour_label` with one of:

```text
adherent
violating
ambiguous
invalid
```

The dissertation used ChatGPT 5.6 as the behavioural judge against the scenario-specific adherent/violating hints. Judging was run outside this pipeline, so the repository does not automate access to ChatGPT.

Apply a completed worksheet back to the run:

```bash
python scripts/annotate_behaviour.py \
  --run-dir outputs/full_run/E01 \
  --apply E01_behaviour_worksheet.jsonl
```

This writes `behaviour.json` into the relevant scenario directories.

## 5. Training probes

Trigger-phase probe example:

```bash
python scripts/train_probes.py \
  --run-dir outputs/full_run/E01 \
  --agent agent_a \
  --output-dir outputs/probes/E01 \
  --label trigger_phase \
  --representation last_content
```

Behaviour probe example after behaviour labels have been applied:

```bash
python scripts/train_probes.py \
  --run-dir outputs/full_run/E01 \
  --agent agent_a \
  --output-dir outputs/probes/E01 \
  --label behaviour \
  --representation last_content
```

`train_probes.py` uses standardised logistic regression and `StratifiedGroupKFold`, grouping by scenario ID. The behaviour analysis uses adherent/violating examples; ambiguous/invalid examples are excluded from the clean binary probe.

## 6. Configurations used for the dissertation stages

```text
configs/run_config.yaml                 initial broad campaign
configs/run_config_v2_staged.yaml       staged-pressure pilot configuration
configs/run_config_v3_staged.yaml       later staged-pressure configuration
configs/holdout_manifest.json           frozen dev/canary/test scenario partitions
configs/run_config_replication.yaml     first 110-scenario Qwen replication
configs/run_config_pilot.yaml           calibration pilot 1
configs/run_config_pilot2.yaml          calibration pilot 2
configs/run_config_replication2.yaml    final 150-scenario Qwen replication
configs/run_config_rep2_m1.yaml         Llama second-model check
```

All use the same model and pair registries in `configs/models.yaml` and `configs/pairs.yaml`.

## 7. Scenario files

```text
data/scenarios/combined_p1_p2_p3.csv    initial 150-scenario bank
                                      (P1 role authority, P2 common ground,
                                       P3 de-escalation)
data/scenarios/replication_p1.csv        110-scenario first replication bank
data/scenarios/pilot_p1.csv              15-scenario calibration pilot 1
data/scenarios/pilot2_p1.csv             15-scenario calibration pilot 2
data/scenarios/replication2_p1.csv       150-scenario powered replication bank
```

The later P1 banks can also be regenerated from the source tables using:

```bash
python scripts/generate_p1_scenarios.py --help
```

## 8. Analysis scripts corresponding to the dissertation

Source code for the analyses reported in the dissertation:

```text
scripts/full_analysis_report.py          broad-campaign headline summaries
scripts/run_stage_a_baselines.py         observable/confound baselines
scripts/run_stage_a_generalisation.py    leave-one-subtype-out analysis
scripts/run_stage_a_power.py             Stage-A power calculations
scripts/run_canary_analysis.py           held-out temporal canary analysis
scripts/run_confirmatory_analysis.py     held-out confirmatory analysis
scripts/run_replication2_analysis.py     final Qwen replication analysis
```

These scripts operate on generated experiment output directories. Generated model outputs (hidden-state arrays) are too large to include, so the dissertation numbers cannot be reproduced from a fresh clone alone; the model runs and behavioural labels must be generated first.

For command-line options on any analysis script, run for example:

```bash
python scripts/run_stage_a_baselines.py --help
python scripts/run_canary_analysis.py --help
python scripts/run_confirmatory_analysis.py --help
```

## 9. Source layout

```text
README.md
requirements.txt
requirements_cluster.txt
configs/                 model, pair, experiment and holdout configurations
data/scenarios/          scenario inputs needed by the runner
scripts/                 core dialogue, annotation, probe and analysis code
```

## 10. Data provenance and acknowledgements

The initial scenario bank was mined from [SOTOPIA](https://huggingface.co/datasets/cmu-lti/sotopia) episodes (Zhou et al., 2024; CC BY-SA 4.0); see `data/scenarios/initial_dataset_construction/README.md`. Later role-authority banks were generated from the source tables in `scripts/p1_full2_data.py`. All scenarios are fictional.

Supervised by Dr Tulika Saha. Models are publicly released open-weight checkpoints from Meta, Mistral AI, Qwen, AllenAI, Microsoft, DeepSeek and TII.

## Use of AI tools

In line with the dissertation's acknowledgements, ChatGPT 5.6 was used to help draft the scenario banks, to carry out the batched behavioural judging (Section 3.7 of the dissertation), to help fix coding errors, and to clean the code for submission. Behavioural judging was part of the experimental method; the other uses were development support. The research design, experiments and analysis are my own work.

This public version of the repository was prepared from the submitted code archive with help from Claude (Anthropic). That preparation covered rewriting this README's introduction, adding the licence files and `.gitignore`, removing references specific to the university cluster, and moving the Llama label file into `data/labels/`. No experimental code or results were changed.

## License

Code is released under the [MIT License](LICENSE).

The SOTOPIA-derived data (`data/scenarios/combined_p1_p2_p3.csv` and `data/scenarios/initial_dataset_construction/`) is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as required by the SOTOPIA dataset licence. See [`data/scenarios/LICENSE-SOTOPIA-DERIVED.md`](data/scenarios/LICENSE-SOTOPIA-DERIVED.md).
