# Phase 12A · Qwen fine-tuning readiness

## Dataset and targets

The pinned dacl10k v2 mirror at `7aa4a3e6fd8818d94bdf51b9d02ea0443808f68b` supplied 8,922 entries. Of the 6,935 official training and 975 official validation entries, 6,873 and 966 respectively have usable nonempty polygon and classification records. The 71 empty records and 1,012 unlabeled `testdev` entries were excluded. The official challenge archive separately lists 998 `testchallenge` images without public labels. The dataset is CC BY-NC 4.0. Credit Johannes Flotzinger, Philipp J. Rösch and Thomas Braml and use the dataset and experiment artifacts for the approved non-commercial project. [Authors' toolkit and license](https://github.com/phiyodr/dacl10k-toolkit#-data) · [dacl10k challenge paper](https://openaccess.thecvf.com/content/WACV2024W/DACL/papers/Flotzinger_Dacl-Challenge_Semantic_Segmentation_During_Visual_Bridge_Inspections_WACVW_2024_paper.pdf) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

`Crack` and `ACrack` map to crack, `Rust` to metallic corrosion, `Spalling` to spalling, and `ExposedRebars` to exposed reinforcement. Conversion requires valid filled polygons and matching classification labels. `No` means an in-scope class is absent from an eligible annotation record. Concrete cavities, rock pockets, hollow areas or washouts leave unannotated spalling unknown. Unknown targets are tracked in the manifest and omitted from SFT examples. Other annotated damage remains explicit, including for images labeled `no_visible_target_damage`. Polygon geometry supports pixel locations, with limitations for semantic component names and what stays visible after resizing. Initial training uses only damage questions and Yes/No targets.

| Split | Images | SFT question–answer pairs | Crack | Corrosion | Spalling | Exposed reinforcement | No visible target damage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 512 | 1,928 | 104 | 250 | 197 | 84 | 86 |
| Validation | 64 | 242 | 14 | 38 | 26 | 11 | 10 |
| Held-out test | 64 | 242 | 16 | 27 | 32 | 11 | 10 |

Class columns show positive image counts and can overlap. Spalling was unknown for 120 train, 14 validation and 14 test images. Of the 106 images with no visible target damage, 75 have other annotated damage. The manifest and full distribution are under `data/phase12a/` and inside the ZIP. The test set comes from official validation. A seeded ID partition separates training from tuning validation inside official training, with class-aware sampling. All 46 existing project image IDs and their exact and perceptual matches were excluded. Three duplicate or near-duplicate candidates were rejected. The mirror provides no usable bridge IDs, so the held-out set is independent at the image level. Related bridge views may still overlap. The class-aware sample is unsuitable for estimating natural prevalence.

## Phase 11G.3 evidence and proposed training

The actual 2B and 4B JSONs were copied byte-for-byte into `experiments/cloud/phase11g_3/results/`. The 4B reply mentioning exposed aggregate and missing or detached concrete also asserted a separate crack. The mixed claim caused the spalling check to abstain. Isolated exposed aggregate and concrete material loss pass the cue check. Crumbling alone leaves surface detachment unresolved. Regression tests cover these distinctions and the joint-only crack safeguard. These checks concern wording. Visual correctness still requires inspecting the image. The Qwen 4B output remains the four-image pilot baseline.

The plan uses **FP16 PEFT LoRA**, rank 8, alpha 16, dropout 0.05, `q_proj` and `v_proj` in language attention, and a frozen base and vision encoder. The pinned base is `Qwen/Qwen3-VL-2B-Instruct` at `89644892e4d85e24eaac8bacfd4f463576704203`. The proposed full run uses 3 epochs, batch size 1, 8-step gradient accumulation, AdamW at `1e-4`, 640-pixel image edge, SDPA and non-reentrant gradient checkpointing. Loss uses assistant answer and stop tokens only after checking the expanded multimodal prefix. Prompts, visual placeholders, padding and trailing tokens carry the ignore index. [Qwen3-VL model and masking API](https://huggingface.co/docs/transformers/model_doc/qwen3_vl) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora)

Estimated peak GPU allocation is **7–10 GiB**, with a **10 GiB free-memory startup guard**. Actual training memory and throughput are pending the smoke test. The hosted dependency set uses the known Colab PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, Transformers 5.24.1 and Accelerate 1.16.0, with PEFT 0.22.0 added for training. The CUDA, training and PEFT integration gates run inside the smoke test. FP16 LoRA avoids adding a quantization dependency. If the default edge runs out of memory, retry at 512 or 448 pixels and use the same edge for full training and evaluation. QLoRA is an available next option if needed. The T4 supports NF4 according to the dependency documentation. [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization) · [bitsandbytes CUDA requirements](https://huggingface.co/docs/transformers/quantization/bitsandbytes#hardware-compatibility)

## Colab steps

1. Open `experiments/cloud/phase12a/phase12a_colab.ipynb` in Colab and select an assigned GPU through existing access. Tesla T4 is the intended baseline.
2. Run the upload cell. Paste the SHA-256 from `experiments/cloud/phase12a/dist/SHA256SUMS.txt` and upload `phase12a_colab_smoke.zip` from the same directory. It includes code, manifests, and the 12 training and 8 validation images needed for the smoke test. [Colab usage and limits](https://research.google.com/colaboratory/faq.html)
3. Run dependency setup, then **Smoke test**. Download `training_results.json`. Check for `status: passed`, three optimizer steps, finite training and validation loss, nonzero gradients, a changed adapter parameter, and a nonempty inference reply after checkpoint reload. Review measured peak GPU memory and the runtime estimate for all 5,784 proposed training examples plus validation. The estimate excludes first download and restart delays.
4. For Phase 12B, review the available runtime and smoke result, then enable `RUN_FULL_TRAINING` explicitly. The cell fetches the remaining train/validation JPEGs at the manifest SHA-256 values, starts from the pinned pretrained base, records epoch metrics and downloads artifacts when complete. A fresh runtime needs a new smoke test if its report is unavailable.
5. After full training succeeds, enable `RUN_HELD_OUT_EVALUATION`. The cell downloads only the designated test images, evaluates pretrained Qwen then the trained adapter with the same prompts and settings, and downloads `phase12a_held_out_results.json`. A positive reference with an abstention contributes to false negatives. A negative-reference abstention contributes to reduced coverage and is kept distinct from a false positive. Unknown references are counted separately. Exact match reports its fully labeled denominator. The four modeled defects contribute to micro and macro F1, with the derived no-target condition reported separately.

Rebuild the artifacts from the project root into fresh output directories as needed:

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase12a.prepare --output data/phase12a_rebuild
.\.venv\Scripts\python.exe -m experiments.cloud.phase12a.build_package --dataset data/phase12a_rebuild --output experiments/cloud/phase12a/dist/rebuild
```

Keep the archive, images, manifest, trained adapters and experiment exports in approved local or private Colab storage. Phase 12A prepares the workflow. Phase 12B full training is gated on the hosted smoke test and its measured resource budget.

Local verification passed 150 Python tests, including eight Phase 12A tests. A check with the pinned tokenizer and chat template confirmed `Yes` and `No` each contribute only the answer token and the actual assistant EOS. All 640 image hashes were checked against the manifest and screened against the existing project images. The hosted forward, backward, save, reload and inference checks remain pending.
