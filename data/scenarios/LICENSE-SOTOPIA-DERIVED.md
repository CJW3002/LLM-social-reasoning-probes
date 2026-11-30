# Licence for SOTOPIA-derived data

The following files are derived from the SOTOPIA episode dataset
(Zhou et al., 2024; https://huggingface.co/datasets/cmu-lti/sotopia),
which is released under the Creative Commons Attribution-ShareAlike 4.0
International licence (CC BY-SA 4.0):

- `combined_p1_p2_p3.csv` (scenarios adapted from SOTOPIA episodes; the
  `source_dataset` column records the original episode id)
- everything in `initial_dataset_construction/` (candidate lists and pools
  that quote SOTOPIA episode text)

These files are therefore distributed under **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/), not the MIT licence that
covers the code. Changes were made: episodes were filtered, ranked and
rewritten into role-authority, common-ground and de-escalation scenarios.

Citation:

> Xuhui Zhou, Hao Zhu, Leena Mathur, Ruohong Zhang, Haofei Yu, Zhengyang Qi,
> Louis-Philippe Morency, Yonatan Bisk, Daniel Fried, Graham Neubig and
> Maarten Sap. "SOTOPIA: Interactive Evaluation for Social Intelligence in
> Language Agents." ICLR 2024.

The other scenario banks (`pilot_p1.csv`, `pilot2_p1.csv`, `replication_p1.csv`,
`replication2_p1.csv`) were generated from this project's own source tables in
`scripts/p1_full2_data.py` and are not SOTOPIA-derived.
