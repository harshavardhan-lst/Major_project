# Phase 13D · Evidence-derived visual details

Phase 13C returned valid damage checks and a clear view for both photos. The separate component and location prompts returned `Uncertain` in all four calls, so the report left those fields blank. The trace records the answers without explaining why Qwen abstained. Image 1 failed the rubric's location requirement. Image 2 stopped at incomplete coverage because the positive corrosion response lacked material-specific evidence.

Phase 13D recovers explicit locations, spans and components from screened descriptions. A span can remain unclassified for severity. A named component alone leaves its damage location unresolved. Details remain associated with their own finding. The existing rubric runs on each screened finding, and the overall grade remains subject to unresolved damage checks, view limitations and sufficient grade evidence. The report, Markdown export and comparison page show the individual provisional grades. Human engineer review is required.

## Retest in the current Colab runtime

1. Stay in the working Phase 13C GPU session. Paste [this one retest cell](../../experiments/cloud/phase13d/colab_retest_cell.py).
2. Run it and upload `phase13d_colab.zip` from `experiments/cloud/phase13d/dist/` when prompted. The cell uses known active variables where available and asks for any missing paths. Use the extracted training run containing `training_results.json` and `adapter_epoch_2`, the genuine Phase 13C report JSON, and both exact original photos.
3. The cell downloads `phase13d_bridge_reports_<id>.json` on success. It uses the current runtime dependencies, verifies the existing adapter and photo hashes, and tests CUDA FP16 before loading. The run uses the same checkpoint and prompts. It requires no Drive mount.

For the website, update the React frontend and FastAPI backend with this code. The Phase 13C GPU request and response format is unchanged, so the backend can use a compatible private worker already serving the verified adapter over HTTPS. Follow the [genuine upload acceptance steps](phase13b_finetuned_integration.md#3-start-the-local-dashboard). Verify the two independent uploads and their model traces before treating the website as live. Colab remains the interactive retest environment. [Colab managed runtime limitations](https://research.google.com/colaboratory/faq.html#limitations)
