# Phase 14F · Semantic interpretation and recall recovery

## Audit before implementation

Phase 14E missed 15 known positive labels. Seven were answered No by the detector and eight were proposed by the detector then withheld in the report. The evidence losses included two semantic mismatches, two validation-rule failures, two insufficient-evidence cases, one contradictory structured response and one crop selection failure. The private audit records the exact cue, primary failure and recovery hypothesis for each label.

The original material-loss pattern missed descriptions of removed or broken concrete even when the survey also described a rough boundary or visible aggregate. The corrosion rule sometimes demanded an extra texture description for presence after both views had placed rust on the same metal. Two exposed-metal cases never received a targeted check because already-established or higher-order candidates consumed the crop budget. In one spalling case the lower crop excluded much of the visible material loss. Both the audit and any annotation bounds used for the audit stay outside model inputs.

## Physical evidence interpretation

The single guarded worker still loads the official Q4_K_M base, Q8_0 projector and verified switchable epoch-2 LoRA. It enables LoRA only for the detector. The blind full-image survey and focused evidence check use the unadapted base. The semantic interpreter records physical features separately from the detector answer and final class decision. The controlled vocabulary supports material and geometric equivalents while requiring a relationship between them.

| Finding | Required observation |
| --- | --- |
| Crack | A trace or discontinuity with visible geometry and an anchored solid surface |
| Corrosion | Oxidation linked to visible metal with a distinguishable substrate or marked physical location |
| Spalling | Missing or detached concrete together with a boundary, recess or internal material exposed by the loss |
| Exposed reinforcement | A metal bar with a visible emergence or embedment relationship to concrete, distinct from exterior hardware |

The evidence layer asks at most one additional constrained question for up to two unresolved detector candidates. Established full-frame cues do not consume the focus budget. The focus reply supplies a physical feature and a short visible cue. A choice without matching physical text receives no support. A choice that conflicts with the physical text stays Uncertain, as does a conflict between the two views. The focused view uses the full photo unless the unresolved class and a consistent vertical cue justify a wider, overlapping material-loss or exposed-bar crop. The ledger stores source text, physical features, decision reasons and crop coordinates. The current policy surfaces disagreement with a negative detector result for review. Overall severity stays separate from presence and uses the existing extent safeguards.

## Frozen evaluation and reproduction

The Phase 14E photos are development and regression material. The 14F cohort is newly selected from publisher dacl10k source validation data and excludes the prior project splits, annotated workspace IDs and Phase 14E cohort. Exact and perceptual hashes screen earlier use and near-duplicates. Where available, bridge grouping excludes shared bridges. Each target class has two selection slots, with two negative and two ambiguous slots. Overlapping damage labels yield a different per-class reference count. Source labels have no verified severity grades. [Publisher data and noncommercial license](https://github.com/phiyodr/dacl10k-toolkit#-data)

The [frozen criteria](../../experiments/phase14f/criteria.json) retain the Phase 14E thresholds. The final reports must achieve at least 80% precision and 50% recall with at least one supported true positive per class. The median must stay at or below 35 seconds. The original crack and spalling regressions, structured output, co-resident application memory profile and both software suites must also pass. The frozen protocol records the code, image cohort and reference hashes separately. Detector and report measurements are joined to known source labels only after inference. Positive-reference abstentions count as missed findings.

Once the private cohort is staged, run from PowerShell in the project root.

```powershell
$root = Join-Path $env:USERPROFILE '.bridgeinspect-private\phase14f'
$cohort = Join-Path $root 'cohort-v1\cohort.json'
$protocol = Join-Path $root 'protocol-v1.json'
.\.venv\Scripts\python.exe -m experiments.phase14f.validate --cohort $cohort --freeze $protocol
.\.venv\Scripts\python.exe -u -m experiments.phase14f.validate --cohort $cohort --protocol $protocol
```

The freeze command requires a new path. For an already-frozen cohort reuse the existing protocol. The supervisor keeps the established memory thresholds, progress log, per-question deadlines and cancellation. Supply previous partial result paths as repeated `--resume-from` arguments while keeping the same cohort and protocol. Benchmark and application-profile records stay private. Website routes, inference settings and production storage are outside the implementation changes.

## Copied evidence and the second freeze

The first frozen run recovered coverage, but one source-negative spalling report copied the generic wording of the focus question into its evidence. The first policy, replies and scores were retained. A second policy withholds a finding when its evidence contains a long contiguous copy of the question after filler words are removed. The record retains the original text, its source and the overlap details. The check addresses literal and near-literal copying. A paraphrase or a plausible sentence still requires a sound visual observation and engineer review.

The second run uses `experiments.phase14f.validate_v2`, `cohort-v2` and `protocol-v2.json` with the same command options. It excludes the first cohort and preserves the precision, recall, per-class, latency and application-memory criteria exactly. Its results are scored separately from the first cohort. The first cohort is development material for the copied-text repair and is excluded from the second run's scoring.

## Final validation decision

**NO-GO for website integration.** The second cohort contained 12 previously unused photos with 46 known class decisions and two unknown decisions. The detector recorded 14 true positives, five false positives and four misses. Final reporting retained four true positives and recorded three false positives. Its precision was 57.1%, recall was 22.2%, and F1 was 32.0%. It abstained on 33 of 46 known decisions, including 14 reference positives. No reference-positive crack was detected in this cohort, although the original crack photo still produced crack only. The original spalling photo retained corrosion, spalling and exposed reinforcement.

Three detector-positive spalling cases were withheld for copied question text. Five detector-positive corrosion cases lacked a usable observation of oxidation on metal. Other spalling cases showed disagreement between the structured choice and its description or lacked a recognized material-loss cue. The final reports retained Uncertain severity on all 12 photos. The source annotations have no verified severity grades.

All 20 structured evidence replies passed parsing. Median inspection time was 33.41 seconds, and peak worker memory was 3.08 GiB. A separate genuine inspection completed with Vite, FastAPI and MiniLM/FAISS running, with at least 3.00 GiB available to Windows during inference. All 221 backend tests and 33 frontend tests passed. The raw replies, per-class confusion counts, frozen protocol and regression records are in `.bridgeinspect-private/phase14f` under the Windows user profile.
