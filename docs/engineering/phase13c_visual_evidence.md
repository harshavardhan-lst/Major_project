# Phase 13C · Visual evidence retest

## Findings from the original two inspections

The four fine-tuned damage answers parsed correctly. The separate pretrained question asked whether the surface was “clear enough to assess visible damage,” and the model answered `No` in both runs. The application correctly parsed those answers and would have withheld a visual grade even if the evidence passed. The question mixed camera visibility with the broader ability to assess damage. The export contains no explanation for either answer, so the photos require review to establish whether blur, framing or obstruction actually affected visibility.

| Positive detection | Why the original evidence check rejected its description |
| --- | --- |
| Image 1 · Crack | The lexical check did not recognize a described network of smaller cracks as fracture morphology. A vertical crack by itself also did not satisfy its cue pattern. |
| Image 2 · Corrosion | The check matched “flaky” as concrete spalling even though the description was about rust and texture on metal. |
| Image 2 · Spalling | The line mentioned exposed rebar alongside concrete missing at the pillar base. The evidence check treated the steel reference as an incompatible extra defect. |
| Image 2 · Exposed reinforcement | “Rusted metal bars” triggered the corrosion matcher and caused the reinforcement evidence to fail. |

The original assembler discarded every positive finding once the evidence checks failed. That empty screened observation triggered `uncertain_observation` for both reports. Those reports also had `reference_status: not_configured` because the photo notebook did not use the website's RAG index.

## Current report and worker contract

- The four LoRA recognition prompts and their generation limits are unchanged. The JSON `target_review` and the web report show all four detector answers and the separate model-reported view quality. Positive answers are predictions for engineer review.
- The pretrained base asks about surface visibility using `Clear`, `Limited` and `Uncertain`. Short follow-ups ask for physical appearance and visible spread, then for component and relative location when a cue passes screening. The validator checks the material and physical cue and can accept positively detected defects in the same description. It rejects ambiguous features, unsupported extra labels, measurements, and safety or repair claims. Raw answers and per-field rejection reasons remain available.
- Screened observations feed the existing provisional visual severity rubric and engineering retrieval. The rubric can abstain for limited visibility, incomplete coverage, missing location or insufficient or conflicting cues. A High grade requires widespread extent and pronounced material effects in the same screened finding. Four answers of `No` in a clear view give a target-limited observation and an `Uncertain` grade. Text screening does not independently verify what is in the photo.
- The matching FastAPI and GPU worker releases use `phase13c_observation_v2`. FastAPI checks this selector in readiness and revalidates the response trace locally. The same pinned Qwen3-VL-2B-Instruct revision and Phase 12B LoRA format are used. The training notebook, split and downloaded results are unchanged.

## Retest the original photos in Google Colab

1. Open `experiments/cloud/phase13c/phase13c_colab.ipynb` in Colab. Select **Runtime → Change runtime type → T4 GPU**. Keep the notebook and Drive results private.
2. Run **Verify and extract the source-only package**. Paste the digest from `experiments/cloud/phase13c/dist/SHA256SUMS.txt`, then upload `phase13c_colab.zip` from the same folder. To build another copy from the repository root, choose an unused output directory.

   ```powershell
   .\.venv\Scripts\python.exe -m experiments.cloud.phase13c.build_package --output .\outputs\phase13c\new-package
   ```

3. Run **Set up the same compatible GPU runtime used for Phase 12B**. Dependencies and the pinned base checkpoint are loaded on the hosted GPU runtime.
4. In **Select the completed full-training run in private Drive**, edit `RUN_NAME` to the existing folder name under `MyDrive/BridgeInspect/phase12b/`. Run the cell and mount Drive. For this retest the verifier should print `adapter_epoch_2` with SHA-256 `c5c6442f08dd579e5f2e69486cc9db9207a16e450a3094d5673251b06a06f5a9`, and base revision `89644892e4d85e24eaac8bacfd4f463576704203`.
5. Run **Upload the prior JSON followed by the two original image files**. First upload `bridge_reports_f98d6028.json`. Then upload each original photo when prompted. Use the original image bytes. The notebook matches hashes and restores the original report order even if the upload order changes.
6. Run **Run the two genuine inspections sequentially and save a new export**, then **Download the private export**. Confirm `status: completed` and two reports. The output is named `phase13c_bridge_reports_<id>.json` under `MyDrive/BridgeInspect/phase13c/`. Compare each photo directly against the report’s damage checks, quality answer, screened descriptions and rejected attempts. Review the stated rubric grounds for every grade or abstention. This checks the two photos as a retest. Keep any held-out damage metrics and independent severity evaluation separate.
7. For a local RAG comparison, place the downloaded JSON in ignored `outputs/phase13c/`. In the command below, replace `phase13c_bridge_reports_<id>.json` with the actual filename.

   ```powershell
   $export = '.\outputs\phase13c\phase13c_bridge_reports_<id>.json'
   $comparison = ".\outputs\phase13c\comparison_$([guid]::NewGuid().ToString('N')).json"
   .\.venv\Scripts\python.exe -m experiments.cloud.phase13b.compare_exports $export $comparison --adapter-sha256 'c5c6442f08dd579e5f2e69486cc9db9207a16e450a3094d5673251b06a06f5a9'
   ```

   This route uses the cached MiniLM model and existing FAISS index on the laptop. If either report has uncertain severity, lacks relevant citations, or the sources conflict, the comparison leaves priority to the engineer. The export comparison writes a local JSON and creates no dashboard history.

## Live website acceptance

Use the [Phase 13B startup commands](phase13b_finetuned_integration.md) with the Phase 13C code on **both** the approved private CUDA worker and local FastAPI. Require `remote_finetuned` and check that the worker reports `ready`, the expected checkpoint and adapter, FP16, and `observation_contract: phase13c_observation_v2`. Confirm the knowledge index is ready. Sign in as an active engineer. Upload two distinct authorized images in separate **New inspection** sessions. Check that the reports have separate IDs, the expected image hashes and adapter provenance, independent model traces, visible evidence and quality details, and any applicable citations. Then select both reports under **Compare inspections**, confirm the recommendation or reason for abstaining, and record the engineer's review. Verify an unavailable worker blocks a fresh upload without creating a synthetic report.

Live browser uploads depend on an approved CUDA service reachable via verified HTTPS. Managed Colab is used interactively for the notebook retest. Its free managed runtime restricts unrelated web services and use primarily through an external web UI. [Google Colab usage restrictions](https://research.google.com/colaboratory/faq.html#limitations)
