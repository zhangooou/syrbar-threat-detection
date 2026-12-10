# Dataset Inventory

Raw dataset files are not tracked. See [CIC-IDS2017 input notes](cic-ids2017/README.md) for the Assignment 1 source and audit procedure.

| Dataset | Track | Input | Split and data checks |
| --- | --- | --- | --- |
| CIC-IDS2017 | Network intrusion detection | Flow features and traffic labels | Inventory captures, check duplicate flows, preserve attack-type labels for the separate held-out evaluation. |
| PhiUSIIL | Phishing URL classification | URL strings and phishing labels | Check duplicate URLs and related domains across splits. Treat URLs as text; do not visit them. |
| Loghub HDFS_v1 | Log anomaly detection | Event sequences and anomaly labels | Group events by HDFS block before splitting; keep each block in only one split. |

For each imported dataset, document the official source, release or archive name, license and redistribution terms, and any transformations. Check file sizes before choosing storage. Keep split definitions separate from raw input files so the same records can be reused in model comparisons.
