# Manual visual review for Phase 5.8

Copy the form for each model and case. Use the neutral case ID in the raw capture to open the corresponding photo from the inference ZIP. Review the response against the photo before consulting the verified annotation. The annotation provides the saved reference, and a suspected error or disagreement belongs in the review notes.

| Review field | Entry |
| --- | --- |
| Case ID, model, prompt profile, reviewer | |
| Narrative component identification | Supported / unsupported / unclear / absent |
| Structured component identification | Supported / unsupported / unclear / absent |
| Damage identification by mode and label | For each claim, record supported / unsupported / unclear. Name any visible missed damage separately. |
| Damage location by narrative and structured mode | Supported / unsupported / unclear / absent |
| Visible evidence by narrative and structured mode | Supported / unsupported / unclear / absent |
| Unsupported visual claims | Quote the claim and describe the visible basis for disagreement. |
| Appropriate uncertainty by mode | Appropriate / overconfident / unnecessarily hesitant / unclear |
| Instruction compliance by mode | Note format, unsupported measurements, hidden defects, safety or repair claims, and any truncation. |
| Consistency across modes | List agreements, contradictions and unresolved differences. Mark location and evidence as inapplicable for decomposed mode. |
| Verified-reference disagreement after visual review | |

Check the raw text when the structured parser falls back. Record an apparent improvement in explanation quality separately from agreement with the reference labels.

## Optional narrative coding for descriptive metrics

Code what the narrative explicitly asserts or denies. Use `uncertain` for ambiguous, hedged, or unaddressed labels. Silence leaves a label unresolved. The reviewer should code from the raw response independently of the reference. The separate visual review above assesses whether the claims are supported by the image.

Save the decisions as a JSON object keyed by completed narrative trial ID from the raw export. Values for each class are `yes`, `no`, or `uncertain`. Omitted classes stay unresolved. This empty template can be populated with the trial IDs from the export:

```json
{}
```

Accepted class keys are `crack`, `corrosion`, `spalling`, `exposed_reinforcement`, and `no_visible_damage`. Set `upload_narrative_mapping` to `True` in the baseline evaluation cell and upload the coding JSON after the reference ZIP.
