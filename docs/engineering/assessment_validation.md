# Visual assessment validation - 21 December 2026

**Decision: NO-GO for reliable prioritization.** This is a photographic screening rubric. It has no independent engineering validation for assigning condition ratings, measuring cracks or assessing capacity.

## What was observed

The four saved local CPU reports in the local validation database all abstained on overall severity. One had no accepted finding, one had limited visibility and two had incomplete assessments. Both recorded attribute responses failed the four-line enum contract. In one case the model supplied a description of shallow chipping and other defects instead of a permitted appearance choice. Its distribution and position also lacked matching evidence. Detector answers alone cannot resolve those gaps. Older reports omit raw survey and clarification text, so individual rejected cues cannot be reconstructed from them.

The worker prepares an aspect-preserving image, checks four damage targets with LoRA enabled, switches LoRA off for physical observations, checks targeted views when needed and screens findings. A clear, unambiguous survey permits a focused JSON question for each supported class. The application keeps the raw survey, clarification, attribute answer and validation reason. It checks the location against the description, class-specific appearance and evidence of spread. An invalid answer remains unresolved. A verified position such as "across most of the lower face" can now match "lower face". The original four-line prompt remains available to older clients.

The provisional rubric requires a location and credible observation. Localized superficial findings can be Low. Distributed or widespread effects or a pronounced effect can be Moderate. High requires widespread damage and pronounced effects on the same finding. A limited view or unresolved target can keep the overall grade Uncertain. [FHWA LTBP protocol FLD-DC-VIC-004](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/16007.pdf#page=274) informs documentation of element, affected area and exposed reinforcement. The project's grade thresholds remain provisional. Retrieval supplies context after visual interpretation.

## Genuine regression and website checks

The original photos were matched by SHA-256 to saved Phase 14F outputs. Replaying both orders with local MiniLM and FAISS returned review required in both directions, with one relevant citation for the crack photo and three for the other photo. Both views were graded Uncertain. Two further pairs from the four saved reports also abstained in both orders. These were exploratory pairings by time, with no independently reviewed priority. Swap consistency on abstentions alone gives no evidence of ranking accuracy.

A fresh standalone crack photo took 38.61 seconds including startup and switch checks. It retained cracking and reported limited visibility. Windows paging interrupted the second photo. The two-photo browser flow authenticated and displayed both previews but memory protection stopped analysis before the first report. Temporary-database Chrome tests with explicitly synthetic data exercised the result page, review, downloads, accounts and authorization. They establish UI behavior only.

## New evaluation protocol

The frozen 40-photo dacl10k cohort is private. It contains seven selections per target class, seven target negatives and five ambiguous photos. Seventeen have more than one positive target. Only one target negative has no other source label. Human review must check visibility, severity diversity and the absence of damage. The selection excluded the Phase 12 split, project manifest, previous Phase 14E/F cohorts and supplied regression photos by identifiers, content hashes and perceptual hashes where available. Unknown bridge identifiers prevent assurance of bridge-level independence.

The first run stopped during adapter preflight at 2.07 GiB peak worker working set, 3.70 GiB minimum available physical memory and eight consecutive high-paging samples. No independent photo completed. Retain the frozen cohort and protocol. The first image was used for the switch probe. Keep the cohort sealed against tuning.

Have a separate engineer review the images without predictions. Use severity-review.csv to record visibility, location, spread, material effects, evidence and Low, Moderate, High or Uncertain. In priority-review.csv choose A, B, equal or insufficient and record the reason. Enter the reviewer and yes in verified only after review. Keep these files under outputs/assessment-v1. The review forms are independent of the training data.

The frozen gates in experiments/assessment_criteria.json retain the Phase 14F conditions and add at least 30 graded severity references, 80% agreement, zero High underestimates, at most 20% abstention, 20 reviewed pairs with all four outcomes, 80% priority agreement and 100% swap consistency. These are project acceptance targets. Review reference coverage before interpreting any score. Accuracy counts abstentions as incorrect on known labels. Recall counts positive abstentions as misses. Unknown references are excluded. Underestimation counts only lower definite grades.

After memory pressure is resolved, use new output paths. Run the scoring command after the worker exits and the reviews are ready.

```powershell
$root = 'outputs/assessment-v1'
.\.venv\Scripts\python.exe -m experiments.assessment "$root/independent" --output "$root/run-02" --resume-from "$root/run-01/results.json"
.\.venv\Scripts\python.exe -m experiments.score_assessment $root "$root/run-01/results.json" "$root/run-02/results.json" --output "$root/metrics-02.json"
```

## Historical regression metrics

The 12 previously evaluated Phase 14F photos are development data. These values describe the earlier model run, before the current corrections. Each row is a binary confusion matrix with separate abstentions on positives (AP) and negatives (AN). FN here counts explicit negative answers only. Percentages use known references.

| Stage | Class | Known | TP | FP | TN | FN | AP | AN | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| detector | crack | 12 | 0 | 2 | 8 | 2 | 0 | 0 | 66.7% | 0.0% | 0.0% | 0.0% |
| detector | corrosion | 12 | 6 | 1 | 5 | 0 | 0 | 0 | 91.7% | 85.7% | 100.0% | 92.3% |
| detector | spalling | 10 | 6 | 1 | 2 | 1 | 0 | 0 | 80.0% | 85.7% | 85.7% | 85.7% |
| detector | exposed_reinforcement | 12 | 2 | 1 | 8 | 1 | 0 | 0 | 83.3% | 66.7% | 66.7% | 66.7% |
| detector | micro | 46 | 14 | 5 | 23 | 4 | 0 | 0 | 80.4% | 73.7% | 77.8% | 75.7% |
| report | crack | 12 | 0 | 2 | 1 | 0 | 2 | 7 | 8.3% | 0.0% | 0.0% | 0.0% |
| report | corrosion | 12 | 1 | 0 | 2 | 0 | 5 | 4 | 25.0% | 100.0% | 16.7% | 28.6% |
| report | spalling | 10 | 1 | 0 | 1 | 0 | 6 | 2 | 20.0% | 100.0% | 14.3% | 25.0% |
| report | exposed_reinforcement | 12 | 2 | 1 | 2 | 0 | 1 | 6 | 33.3% | 66.7% | 66.7% | 66.7% |
| report | micro | 46 | 4 | 3 | 6 | 0 | 14 | 19 | 21.7% | 57.1% | 22.2% | 32.0% |
