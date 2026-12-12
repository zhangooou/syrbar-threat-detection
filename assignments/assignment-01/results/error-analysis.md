# Error analysis

These cases come from the frozen test set. All are from the Friday afternoon DDoS capture; row numbers are one-based data rows, excluding the header. The MLP seed is 42, selected by convention rather than test performance. Scores are model outputs, not calibrated probabilities of a real incident. Raw feature values below were checked against the original Friday DDoS CSV. The [case data](errors.json) records label, thresholds and the five strongest feature deviations for each case. Deviations are measured relative to rows in the same retained test capture; they are not causal explanations or feature attributions.

| Case | Source row and label | MLP score (cutoff 0.813) | Trees score (cutoff 0.224) |
| --- | --- | ---: | ---: |
| MLP false positive | 372 · BENIGN | 0.999 → alert | 0.004 → no alert |
| MLP–tree disagreement | 201,055 · BENIGN | 0.025 → no alert | 0.979 → alert |
| MLP false negative | 168,829 · DDoS | 0.001 → no alert | 0.007 → no alert |

**False positive — row 372.** This benign flow has 25 forward and 29 backward packets. Its `FIN Flag Count` is only 1. Because this flag is rare in the capture, that single occurrence lies 26.6 local SDs above the mean. The next-largest deviation is 1.6 SDs. A rare feature combination in legitimate traffic is a plausible explanation for why a nonlinear network and a tree ensemble place this row on different sides of their decision boundaries. The deviation by itself does not prove the network used this feature or that the label is wrong.

**Disagreement — row 201,055.** Five packets went forward and none came back. All three active-time summaries (`Active Min`, `Active Mean`, `Active Max`) equal 7,013,812 in the CSV, with local deviations of 7.3–8.5 SDs. A tree ensemble can partition this region into high-score leaves, while the MLP's continuous boundary can place the same row on the benign side. These correlated timing measurements describe one unusual flow pattern, not three independent lines of evidence. The labeled class supports the MLP decision for this case, not a claim of global superiority.

**False negative — row 168,829.** The CSV reports only five packets over a flow duration of 117 microseconds. That produces 42,735 packets/s and 12,000,000 bytes/s. A short observation window can give a small packet count an extreme rate, so a rate outlier need not resemble the multi-feature attack patterns seen during training. It has high local deviations in the minimum backward-packet length and byte rate, but both detectors still score it low. This is consistent with atypical feature combinations from a held-out class not aligning with the training decision boundaries. It is not simply a score just below either cutoff. The broader evidence is that none of the five runs detected any of the 236 labeled attacks in that slice at its locked threshold. The slice has only 1.44% attack prevalence, against 36.69% in the complement, so weighted F1 can look high even with zero attack recall.

The examples were chosen to cover observed failure categories. They are not a representative sample of the test set. The [per-run metrics](metrics.csv) and [shift table](shift_metrics.csv) carry the denominators and confusion counts.
