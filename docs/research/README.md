# BI-RD-001 | Bridge Visual Damage Index research

This directory documents the interfaces available for investigating visual deterioration. No BVDI formula or validated severity thresholds have been adopted.

The portal processes each upload independently. Qwen identifies candidate defects and gathers visual evidence. Screening can withhold findings or leave severity **Uncertain**. Engineering references provide context. They cannot establish whether damage is visible. The comparison requires human review.

SegFormer and the Qwen mask checks are offline experiments. Image coordinates and mask pixel counts cannot establish real dimensions or the fraction of a structural surface affected.

## Interface snapshots

The Qwen stage catalog and array specification describe model inputs and outputs. The remaining JSON files describe data contracts. Application code also enforces checks beyond the schemas.

- [DetectorAnswers](bvdi/schemas/DetectorAnswers.json) define the four damage detector answers and abstention option.
- [QwenStages](bvdi/schemas/QwenStages.json) document Qwen survey, clarification and focused observation contracts.
- [StructuredObservation](bvdi/schemas/StructuredObservation.json) describe structured observations and their validation status.
- [VisionResult](bvdi/schemas/VisionResult.json) capture vision response traces alongside parsed findings.
- [arrays](bvdi/schemas/arrays.json) specify SegFormer input normalization, coordinates and mask formats.
- [SegFormerExamples](bvdi/schemas/SegFormerExamples.json) document segmentation example outputs and peak memory fields.
- [HybridScreening](bvdi/schemas/HybridScreening.json) define the offline hybrid screening output contract.
- [VisualAttributes](bvdi/schemas/VisualAttributes.json) document the physical attributes accepted by visual screening.
- [SeverityCall](bvdi/schemas/SeverityCall.json) specify severity assessment inputs and optional attributes.
- [SeverityAssessment](bvdi/schemas/SeverityAssessment.json) describe severity grades, rule identifiers and supporting evidence.
- [TargetReview](bvdi/schemas/TargetReview.json) separate screened findings from unresolved detector responses.
- [Report](bvdi/schemas/Report.json) document the inspection report and assessment provenance.
- [Inspection](bvdi/schemas/Inspection.json) specify the saved inspection and review envelope.
- [ReviewerPair](bvdi/schemas/ReviewerPair.json) define paired engineer-assisted review inputs.
- [Comparison](bvdi/schemas/Comparison.json) document priority outcomes and human review requirements.

## Private materials

The local research kit includes the photographs, masks, case records, working tables and offline viewer. These materials and their ZIP stay outside Git. Keep independent engineering labels separate from model predictions.
