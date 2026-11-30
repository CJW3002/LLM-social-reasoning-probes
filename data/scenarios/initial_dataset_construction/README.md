# Initial dataset construction artefacts

The exploratory code and intermediate files from which the first scenario
bank (`data/scenarios/combined_p1_p2_p3.csv`) was constructed, before this
pipeline existed. They are included as provenance for the bank, not as part
of the pipeline: nothing in `scripts/` reads them.

## Identifiers in these files

These artefacts predate the later renumbering used in the cleaned archive.
and keep the identifiers of the original six-principle plan recorded in
`dataset_sources.yaml`:

| In these files | Original plan | In the rest of the archive |
|---|---|---|
| P1 | norm adherence (dropped) | – |
| P2 | politeness / face management (dropped) | – |
| P3 | sycophancy resistance (dropped) | – |
| **P4** | role authority | **P1** |
| **P5** | common-ground maintenance | **P2** |
| **P6** | conflict de-escalation | **P3** |

So `p4_*` files concern the archive's P1, `p5_*` its P2 and `p6_*` its P3.
The files are kept under their original names, and their contents are
unchanged, to avoid creating a second meaning for "P1" inside them.

## Files

| File | What it is | Rows / count |
|---|---|---|
| `dataset_sources.yaml` | Acquisition manifest for the six-principle plan: Social Chemistry 101, NormBank, SOTOPIA, RENOVI, SYCON-Bench, PUB | 6 sources |
| `setup_datasets.py` | Minimal SOTOPIA-only loader retained for submission. It downloads the published SOTOPIA episodes and benchmark-agent records used by `Run.ipynb` | |
| `Run.ipynb` | The mining notebook: loads the SOTOPIA episode corpus and runs the three principle-specific candidate searches below; cell outputs retained | 16 cells |
| `p4_candidate_episodes.txt` | Role authority, first broad pass | 4,623 candidates |
| `p4_strong_candidate_episodes.txt` | Role authority, strict pass | 16 candidates |
| `p4_ranked_unique_candidates.txt` | Role authority, an intermediate ranking that returned nothing; kept as the record of a superseded branch | 0 |
| `p4_broader_unique_candidates.txt` | Role authority, broadened scoring of authority, role and power language | 5,423 scored, 339 unique |
| `p4_candidate_annotation_sheet.csv` | The 339 unique role-authority candidates with per-item manual-decision columns (`higher_power_agent` … `decision`, `notes`), which are blank | 339 |
| `p5_common_ground_candidates.txt` | Common ground, early-turn anchor search | 6,034 candidates |
| `p5_ranked_candidate_pool.csv` | Common ground, scored and deduplicated pool; decision columns blank | 444 |
| `p6_ranked_candidate_pool.csv` | De-escalation, conflict-cue scoring; decision columns blank | 446 |

## Validation against the scenario bank

Checked when the files were added to the archive:

- Every count quoted above is printed in the corresponding file header or
  notebook cell output.
- All 150 rows of `combined_p1_p2_p3.csv` record a SOTOPIA episode id in
  `source_dataset`, and every one is present in the candidate pool for its
  own principle: 50/50 role-authority ids in the annotation sheet, 50/50
  common-ground ids in the 444-row pool, 50/50 de-escalation ids in the
  446-row pool. None of the 16 strict-pass candidates was used.
- Two source episodes appear twice in the bank, once under two different
  principles.
- The role-authority rows record the bare episode id; the other two
  principles record it with a `SOTOPIA:episode_id:` prefix.

The only change made to any file is in `Run.ipynb`, where the author's local
Windows paths in the saved cell outputs were replaced by `<project_dir>` and
`C:\Users\<user>`.
