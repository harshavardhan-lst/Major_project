# Independent engineering review

Use the private blind-review ZIP. Work from the photographs before seeing any model output. Return the two CSV files separately from images or predictions. Record the reviewer, evidence, limitations and verified flag for every reviewed case. A second reviewer should resolve disputed grades. Never fill gaps using filenames.

## Photo review

Identify the visible component, location, material and usable area. For any proposed coverage measurement supply a binary PNG named after the image, with white for the assessable component and black for background, occlusions and unrelated surfaces. Use the upright image with its longest edge limited to 640 pixels, without padding. Reject unusable perspective or ambiguous boundaries. Record the effect independently of extent. A mask measures projected image coverage only. It provides no physical dimensions or load capacity.

| Finding | Check independently | When to withhold |
|---|---|---|
| Cracking | Individual lines versus a network, visible separation or displaced concrete | Unclear joints, missing scale for a width-dependent decision or an unsuitable area proxy |
| Corrosion | Surface rust versus visible pitting | Staining alone or unclear metal surface |
| Spalling | Shallow chipping versus visibly detached pieces | Shadows, cavities or unclear loss of material |
| Exposed reinforcement | Visible bar boundaries and surface condition | Exposure alone cannot demonstrate metal loss |

## Proposed screening rules for review

Require a clear, complete view and independently supported location, extent and material effect. Provisional Low requires localized, superficial effects. Moderate requires distributed damage or pronounced material effects with sufficient detail. High requires both widespread damage and pronounced effects. Return Uncertain if any finding is unresolved. For several complete findings use the highest grade. The reviewer's independent reference grades take precedence over these proposals for evaluation.

In a separate copy of criteria.json, approve only defensible classes. Supply the source and section, approval identity and version. For each approved class specify two fractional bounds between zero and one in ascending order. At or below the first is localized, at or above the second is widespread. The interval between is distributed. Leave null if surface fraction cannot establish distribution, for example with thin cracks. Reject the proxy rather than guessing thresholds. Document the applicable component, material, exclusions and rationale with the decision. Do not tune bounds against the blinded validation results.

## Pair review

For each pair record A, B, equal or insufficient and the deciding visible evidence. Use visual screening priority for earlier professional inspection only. Abstain for conflicting guidance, missing context or incomparable views. Record human review with verified=yes and reviewer identity. Neither a grade nor inspection order certifies safety.
