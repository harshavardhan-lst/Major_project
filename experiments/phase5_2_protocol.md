# Phase 5.2 development comparison protocol

Use the same manifest rows with `verified` status and the `development` split for both prompt variants. Keep unverified, unassigned, and test rows out of the comparison. Record the manifest hash and pinned 256M checkpoint revision.

## Standalone two-trial pilot

Close VS Code and Codex, then open PowerShell separately. Run these commands from the project root.

```powershell
& .\experiments\run_phase5_2_pilot.ps1 -PreflightOnly
& .\experiments\run_phase5_2_pilot.ps1
```

The first command checks the selected row, cached checkpoint, and available memory without starting inference. The second checks memory again before each worker and runs the narrative prompt followed by the structured prompt on `dacl10k_v2_train_2594`. It stops if it cannot complete a trial safely. Ctrl+C during a trial stops the worker the supervisor launched.

Each attempt prints two new timestamped paths under `experiments/`. The `phase5_2_pilot_<timestamp>_raw.jsonl` file captures each completed response, structured output, timing, peak worker working set, and stop or error status. The `phase5_2_pilot_<timestamp>_memory.jsonl` file captures available RAM and sampled worker-tree working set about every 200 ms. Both files are Git-ignored. A preflight-only check creates neither file. Once raw output is saved, apply the scoring rules below in a separate record.

## Capture

1. Follow the memory procedure in the project README. Require at least 5 GiB available physical memory before starting. Run one CPU worker at a time. Stop when system available memory drops below 1 GiB or the worker tree approaches the 8 GiB working-set limit. Save completed trials before starting the next one.
2. Use the cached 256M checkpoint offline. Keep the original prompts, image preprocessing, CPU float32 settings, greedy decoding, and 150-token limit. Pass only the prepared image pixels and selected prompt into inference. Keep the image ID, original file path, source labels, and manifest observations outside the model input.
3. Write the raw response, image ID, prompt variant, timings, memory measurements, and diagnostics to a new local raw log. Include the structured JSON for the structured variant. Record parser fallbacks, worker errors, and memory interruptions distinctly. Label peak process working set and peak sampled working set separately if both are measured. Keep the raw log before joining any reference labels or reviewing outputs. Save the scored comparison in a second file.

## Score against the development annotations

Read each answer as a whole. Capture short verbatim excerpts for component, location, and evidence in the narrative variant. Mark omitted fields missing. For the structured variant, preserve the parser fields and status, including nulls. Review any rejected raw answer for usable observations or unsupported statements, but keep the delivered structured result as a fallback.

| Narrative wording in context | Coding rule |
| --- | --- |
| A crack, fissure, or fracture explicitly reported as visible | `crack` |
| Rust, corrosion, or oxidation explicitly reported as visible | `corrosion`. Staining alone or an uncertain cause does not establish corrosion. |
| Spalling or concrete visibly missing, flaked, or broken away | `spalling`. Generic roughness or discoloration is insufficient. |
| Visible exposed steel identified as rebar or reinforcement | `exposed_reinforcement`. Generic steel hardware does not count. |
| An explicit clear view with no visible target defects | `no_visible_damage`. Negating one defect or saying only “No” is insufficient. |
| An explicit inability to assess, with the reason if given | `uncertain`. Preserve tentative defect language separately. |

Record all independently stated positive labels. Treat negation as absence of that individual label, and retain alternatives and tentative claims as ambiguous unless the response separately makes a definite finding. Record empty replies, yes/no-only replies, echoes, and unresolvable answers as unmappable rather than as negative predictions. Use an empty predicted-label array with the reason when no label can be mapped.

- Report exact label-set agreement on mapped, definite pairs and disclose the denominator and the number of unmappable and abstained responses separately. For definite references, count definite predicted target labels absent from the reference as provisional extras and reference target labels absent from a definite prediction as provisional misses. Keep abstentions separate and show how many reference labels were left unanswered by them.
- Report full and partial coverage of the multi-label references. On reference-uncertain rows, compare reasoned abstention, parser fallback, unmappable output, and definite claims separately. Defer adjudication of disputed claims.
- Report whether the answer supplies a component, a location where applicable, evidence, and a reason when uncertain. Summarize usability with explicit counts of usable outputs, fallbacks, and outputs requiring manual interpretation.
- A label absent from a reference is not proof that the visual claim was false. Mark claims about the component, location, visible appearance, and any disputed damage as requiring human review against the image. Flag out-of-scope statements such as measurements or safety claims from text separately.
- Compare inference time and observed memory only for completed trials. Report this small development comparison separately from any later held-out evaluation. Exposed reinforcement is currently absent from the development references.
