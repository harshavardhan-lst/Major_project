# Visual screening of concrete bridge photographs

This is a research rubric for ordering professional photo review. The four names are
BridgeInspect categories. No agency endorsement or independent engineering
validation has been obtained. Do not convert these grades to bridge condition
ratings, repair urgency, capacity or safety decisions.

## Evidence required

Use one finding at a time on a clearly visible component. Record location, the
visible pattern, material changes, obscured areas and any contrary observations.
Qwen supplies candidate identities and descriptions. A raw SegFormer peak can
help direct attention but cannot establish spread, depth, separation or steel loss.
Even agreement cannot establish that the complete affected surface is visible.
The website keeps these masks outside grading until localization passes validation.

| Finding | Useful qualitative checks | Insufficient alone |
|---|---|---|
| Cracking | Separate lines across distinct areas, displacement of adjacent concrete | A branch, shadow, joint or long line |
| Spalling | Patches of missing cover, detached or hanging concrete | Dark area or bare steel alone |
| Corrosion | Rust on metal, clear surface change or confirmed pitting | Staining on concrete or colour alone |
| Exposed reinforcement | Visible bars emerging from lost cover, separately documented material effects | Bar count or exposure alone |

## Existing provisional rule mapping

* **Low** requires both localized and superficial deterioration. Four negative
  detector answers alone cannot establish Low.
* **Moderate** requires distributed or widespread deterioration, or a pronounced
  visible material effect, without the combination required for High.
* **High** requires widespread deterioration and a pronounced effect on the
  **same finding**, such as displaced concrete across much of a visible face.
* **Uncertain** takes precedence for a limited view, unresolved identity,
  contradictory observations, missing location or inadequate evidence. A cue
  such as branching does not establish distributed cracking. Never infer a
  depth, width or section loss from an unscaled photograph.

Use the highest supported individual grade only after every finding is resolved.
Compare the two independent reports only with matching authentic guidance for
each and no conflicting references. A higher grade suggests earlier professional
inspection. Equal grades give equal visual priority. Otherwise withhold ranking.
Engineer-entered observations stay separate from automated reports.

## Basis and limits

* [FHWA LTBP FLD-DC-VIC-004](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/16007.pdf#page=273)
  motivates documenting the affected element face and location separately from
  field evaluation of material loss and delamination.
* [MnDOT Bridge Inspection Field Manual, Chapter B](https://www.dot.state.mn.us/bridge/pdf/chapter-b.pdf)
  distinguishes cracking patterns, spall dimensions and reinforcement condition.
  Field measurements and structural review cannot be replaced with image pixels.
* [FHWA-RD-01-020, Reliability of Visual Inspection for Highway Bridges](https://www.fhwa.dot.gov/publications/research/nde/01020.cfm)
  reports variability among visual inspectors. Use the [blind review procedure](../../experiments/segformer/engineering-review.md)
  before claiming severity agreement or priority accuracy.
