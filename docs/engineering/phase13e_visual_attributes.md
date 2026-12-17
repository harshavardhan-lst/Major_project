# Phase 13E · Direct visual attributes

The Phase 13D T4 reports recovered an explicit crack location and a concrete column. The crack description lacked a supported rubric extent or appearance category. Image 2 still had an unresolved corrosion prediction, and the accepted spalling and reinforcement descriptions offered no specific location. Both overall grades were Uncertain.

After the existing LoRA recognition and evidence screening, Qwen asks one short question about each supported finding in a clear view. The four-line response asks for extent, relative location, appearance and a concrete description of visible material effects. The validator checks distribution, a matching spatial phrase, and physical cues appropriate for the selected damage class. Measurements, conflicting details, other defect claims and unsupported categories cannot earn a grade. The app passes validated categories to the same provisional rubric. The overall grade uses the highest supported finding only when all findings and target checks are resolved. Engineering retrieval uses the existing index. Priority still requires two eligible inspection reports, applicable references, and human review.

## Retest in the active Colab session

1. Paste and run [the Phase 13E cell](../../experiments/cloud/phase13e/colab_retest_cell.py) in the working GPU notebook. Provide any missing `/content` paths for the extracted training run, the genuine Phase 13D report JSON, and the two original photos.
2. Upload `phase13e_colab.zip` from `experiments/cloud/phase13e/dist/` when prompted. The cell reuses installed packages and the existing checkpoint cache, checks the adapter and image hashes, tests FP16 CUDA, and downloads `phase13e_bridge_reports_<id>.json` after a successful run.

## Genuine website acceptance

Run matching Phase 13E code on the existing FastAPI backend and on the authorized HTTPS CUDA worker. The readiness endpoint must advertise `phase13e_attributes_v3`, the pinned Qwen revision, and the verified LoRA digest. Use `BRIDGE_INFERENCE_MODE=remote_finetuned` and `BRIDGE_REQUIRE_FINETUNED=true` as described in the [website startup runbook](phase13b_finetuned_integration.md). Upload the two original authorized photos separately and check each saved report's image hash, adapter, raw attribute attempts, accepted attributes and provisional severity. Then compare the reports with local engineering references. The site keeps uncertain or ineligible cases for engineer review.
