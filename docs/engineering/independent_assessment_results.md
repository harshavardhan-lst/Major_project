# Independent assessment results

All 40 frozen photographs completed on the local CPU. SHA-256 verification covered the cohort, frozen protocol and each prediction checkpoint before scoring. The blinded engineer review sheets were left untouched. This cohort has now been evaluated and should be treated as regression data if used to change the system.

| Stage | Known decisions | TP | FP | TN | Explicit FN | Abstained on positive | Abstained on negative | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Detector | 155 | 46 | 10 | 87 | 12 | 0 | 0 | 82.1% | 79.3% | 80.7% |
| Final report | 155 | 26 | 6 | 13 | 4 | 28 | 78 | 81.25% | 44.8% | 57.8% |

Five unknown spalling references were excluded. Positive abstentions count as recall misses. Corrosion detector recall was 100% and spalling precision was 100%, but the final reports retained only 7 of 15 corrosion positives and 6 of 24 spalling positives. Crack reports retained 6 of 11 positives with four false positives. Reinforcement reports retained 7 of 8 positives with one false positive.

All 40 severity results were Uncertain. The overall rubric recorded uncertain observations on 14 photos, limited or unknown view on 12, incomplete attribute assessment on 12 and target-scope-only on two. Of 33 reported findings, 33 lacked validated focused extent, location and appearance, and 32 lacked validated focused evidence. Of 21 focused responses, 18 failed the one-short-material-description rule. These counts concern severity attributes. A finding may separately contain accepted damage evidence. Engineering severity and priority agreement remain unmeasured.

The worker processed one image at a time. The runner checkpointed each image and verified it before resuming. Five non-mapped attempts completed no images. Six explicitly memory-mapped attempts completed 2, 13, 6, 9, 8 and 2 respectively with the existing guards. The first five mapped attempts stopped on sustained hard-page I/O. System-wide counters alone cannot distinguish model file paging from unrelated disk-backed page faults. No false-positive classification was established.

Completed images used 1,330.2 seconds in total, with a 32.18-second wall-time median and a 16.83 to 64.73-second range. All checkpoint-run attempts consumed 1,692.2 seconds excluding recovery sleeps. Peak worker working set was 3.64 GiB and the lowest available physical memory sampled during completed images was 2.40 GiB. Memory mapping enabled completion on this host with interruptions. Success did not require reducing memory thresholds.

**Decision: independent inference complete; quality gate failed.** Final precision exceeded the 80% floor and median latency met the 35-second target. Final recall fell below 50%, and severity coverage was zero. Maintain engineer review for all cases.

Private per-image reports, raw responses, attribute validation reasons, memory samples and prompt timings are under outputs/assessment-v1/checkpoints. The aggregate machine-readable report is outputs/assessment-v1/final-independent.json.
