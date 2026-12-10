# CIC-IDS2017: Assignment 1 inputs

## Source and scope

- Upstream: [Canadian Institute for Cybersecurity, University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html). The assignment uses the offline machine-learning flow CSVs, not packet captures.
- Local audit input: [CIC-IDS2017 CSV mirror, pinned revision](https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/tree/4e9edfa727f800b6f595bc2ee7420527156562b2). The mirror preserves separately named captures. This is not a claim of byte-for-byte equivalence to the upstream archive or the instructor-provided copy.
- The upstream notice makes the files available to researchers and requests citation. It does not explicitly allow rehosting. Keep raw files local in `data/cic-ids2017/raw/` pending a decision about redistribution and the course-supplied data. Raw CSVs are not part of this documentation.

Citation: Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018.

## Reproduce the initial audit

Put the eight offline flow CSVs in `data/cic-ids2017/raw/`. From the repository root, run (Python 3.10+, standard library only):

```powershell
python -I scripts/audit_cic_ids2017.py data/cic-ids2017/raw --output data/cic-ids2017/audit.json
```

The audit reports the schema, class counts by CSV, missing and infinite feature values, and globally constant features among finite values. Full-row duplicates count extra occurrences after the first across all files. Cross-capture matches count rows whose exact stripped feature values occur in a different, earlier CSV (alphabetical processing order), after removing the label and recognized identifiers. These matches are leakage candidates, not proof of the same session. The audit does not modify, clean, split, or rebalance the original files.

Before selecting a split, confirm which CSV release the instructor expects and inspect which attack types occur in each capture. Keep original multiclass labels for the split audit and error analysis, even if the first models use a binary label. Capture names can serve as grouping metadata but must not be fed to the models. If the release does not include timestamps or session IDs, do not treat file row order as verified session metadata. Reassess constant and near-constant features using training data only once the split is defined.
