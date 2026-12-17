# Phase 14E · Evidence fusion and validation

## Findings and severity

Phase 14D required a positive crop with new wording before keeping any full-image finding. Its single-class wording filter also rejected descriptions that combined concrete loss with exposed bars. The original crack survey described a branching fracture, but its upper crop was uncertain. The original concrete-loss survey described both missing concrete and exposed bars, and the filter rejected both. These were coverage failures even though all of the survey JSON parsed.

Phase 14E keeps one supervised CPU worker and uses the verified LoRA only for the short detector questions. The blinded base model receives the image for its survey and receives only pixels and a class-specific question for each of up to two targeted crops. The detector answers, reference labels and engineering knowledge stay out of those evidence prompts. Findings record their source cues, crop region, decision and reason. An `Uncertain` or `outside_view` crop does not cancel a physically supported full-frame observation. A contradiction requires an affirmative physical alternative with a matching component at the inspected site. `Rejected` can describe an unsupported claim or an observed alternative. The separate scoring decision records an abstention if visibility or disagreement leaves presence unresolved.

| Class | Physical evidence required |
| --- | --- |
| Crack | A visible fracture trace with geometry or branching, anchored to a surface and a visible position |
| Corrosion | Rust, oxidation or pitting directly linked to visible metal, with a material cue beyond a generic class name |
| Spalling | Visible loss of concrete plus a material cue such as a broken boundary, recess, exposed aggregate or reinforcement revealed by the loss |
| Exposed reinforcement | Identifiable reinforcing bars visibly emerging or exposed through the concrete |

Several defects can share a description when each has its own physical support. A supported finding can retain Uncertain severity. A crop cannot establish full-component extent, and the rubric and engineer-review requirement remain in force.

## Frozen validation

The original two photos and the five Phase 14D reference cases are regression inputs. The independent cohort is selected deterministically from previously unused dacl10k source validation photos. It excludes the Phase 12A training, validation and test IDs, cached candidate IDs, the annotated project dataset and original photos. Exact and perceptual image hashes also screen duplicates. Unknown spalling references in ambiguous images are excluded from scoring. Bridge grouping is applied where metadata supplies it. Source annotations describe damage classes and supply no verified severity grades. The data is limited to noncommercial local evaluation under the publisher's terms. [Publisher dataset and license](https://github.com/phiyodr/dacl10k-toolkit#-data)

[criteria.json](../../experiments/phase14e/criteria.json) records the project gates. At least 12 new photos must complete. The final report must reach micro precision of 0.80 and recall of 0.50 with at least one correctly supported finding per class. The original photos must retain crack, spalling and exposed reinforcement in their corresponding views without adding spalling to the crack photo. At least 95% of structured replies must be valid, median latency must be at most 35 seconds and a real co-resident inspection must complete within the memory protections. All regression tests must pass.

The frozen protocol records hashes for the code, cohort and reference file. Results are joined by image SHA-256. Detector and final-report metrics each include per-class reference counts, TP, FP, TN, explicit FN, positive and negative abstentions, precision, recall, F1 and abstention rate. An abstention on a known positive counts as a miss in recall and F1. Undefined ratios are recorded as null.

## Local commands

Stage once in a new private directory, then freeze after the regression checks and before independently labeled inference. Run from the project root.

```powershell
$root = Join-Path $env:USERPROFILE '.bridgeinspect-private\phase14e'
$cohort = Join-Path $root 'cohort-v1'
$freeze = Join-Path $root 'protocol-v1.json'
.\.venv\Scripts\python.exe -m experiments.phase14e.cohort $cohort 'C:\path\crack_1.jpg' 'C:\path\spalling_1.jpg'
.\.venv\Scripts\python.exe -m experiments.phase14e.validate --cohort (Join-Path $cohort 'cohort.json') --freeze $freeze
.\.venv\Scripts\python.exe -u -m experiments.phase14e.validate --cohort (Join-Path $cohort 'cohort.json') --protocol $freeze
.\.venv\Scripts\python.exe -u -m experiments.phase14e.resident 'C:\path\spalling_1.jpg'
```

For a stopped validation, pass each preceding `results.json` as a separate `--resume-from` argument with the same cohort and protocol. The runner verifies their provenance and skips completed hashes. Keep the original results so the scorer can join them later. The resident test starts FastAPI with an isolated database, Vite and the existing local FAISS/MiniLM index. It checks health through the Vite proxy and executes real CPU inference in the private runner while the services are alive. The inference worker is separate from the API routes. The existing 3.25 GiB starting check, 1 GiB stop threshold and sustained-paging protection apply to both test modes.

## Measured outcome

**NO-GO for website integration.** All seven regression photos and twelve frozen validation photos completed. The original crack, spalling and exposed reinforcement were recovered without promoting spalling on the crack photo. The frozen cohort retained 4 of 19 known positive labels and emitted no reference-discordant positives. In particular, it retained zero of seven spalling references and zero of three exposed reinforcement references. The observed recall of 21.1% and missing class coverage failed the frozen gate. All structured replies parsed and all nineteen overall severity results were Uncertain.

The frozen median was 32.32 seconds, and the independent worker reached 3.53 GiB peak working set. One real inspection with FastAPI, Vite, and warmed MiniLM and FAISS completed in 35.77 seconds. Available RAM during that worker run stayed at or above 2.94 GiB. The backend still responded through the frontend proxy afterward. Three paging interruptions in the regression runs were recovered with the same guard and distinct run records.

All 209 backend tests and 33 frontend tests passed. Nine backend regressions specifically cover the fusion states, contradictory crops, co-occurring defects and abstention scoring.
