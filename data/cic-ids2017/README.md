# CIC-IDS2017: Assignment 1 inputs

## Source and scope

- Upstream: [Canadian Institute for Cybersecurity, University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html). The assignment uses the offline machine-learning flow CSVs, not packet captures.
- Local audit input: [CIC-IDS2017 CSV mirror, pinned revision](https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/tree/4e9edfa727f800b6f595bc2ee7420527156562b2). The mirror preserves separately named captures. This is not a claim of byte-for-byte equivalence to the upstream archive or the instructor-provided copy.
- The upstream notice makes the files available to researchers and requests citation. It does not explicitly allow rehosting. Keep raw files local in `data/cic-ids2017/raw/` pending a decision about redistribution and the course-supplied data. Raw CSVs are not part of this documentation.

Citation: Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018.

## Initial audit results

See [audit.json](audit.json) for the per-capture breakdown, class counts, and SHA-256 checksums. All eight CSVs matched the pinned mirror's checksums.

- **2,830,743 rows:** 2,273,097 `BENIGN` and 557,646 labeled attacks.
- **Data quality:** 1,358 missing feature values, 4,376 positive infinities, zero negative infinities, and eight constant features. `Fwd Header Length` appears twice in the header. The replacement character (`�`) in the web-attack labels is present in the source CSV.
- **Split concerns:** 308,381 exact full-row repeats and 194,563 rows with matching model features in an earlier capture. These counts overlap and should not be added. Monday contains only benign flows; using capture days as splits requires checking class coverage.

## Reproduce the initial audit

Put the eight offline flow CSVs in `data/cic-ids2017/raw/`. From the repository root, run (Python 3.10+, standard library only):

```powershell
python -I scripts/audit_cic_ids2017.py data/cic-ids2017/raw --output audit-recheck.json
```

The audit reports the schema, class counts by CSV, missing and infinite feature values, and globally constant features among finite values. Full-row duplicates count extra occurrences after the first across all files. Cross-capture matches count rows whose exact stripped feature values occur in a different, earlier CSV (alphabetical processing order), after removing the label and recognized identifiers. These matches are leakage candidates, not proof of the same session. The audit does not modify, clean, split, or rebalance the original files. It preserves column order and duplicate header names in the schema, so use column positions to distinguish repeated names.

## Assignment 1 release and grouping

Use the eight CSV files with their original filenames from the pinned revision above. The preparation script verifies their sizes, SHA-256 hashes, column order and label counts against the committed audit before fitting any model. If you want an independent audit, write to a separate path first so the original checksums remain available for comparison.

The [assignment report](../../assignments/assignment-01/README.md) uses capture files as groups. Session IDs and timestamps are unavailable in this release. [The split audit](../../assignments/assignment-01/results/split_audit.json) records train-only pruning, imputation and scaling, plus every column decision and class count before and after deduplication.
