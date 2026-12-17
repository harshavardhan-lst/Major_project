# Phase 13C · Private Kaggle GPU retest

Run these commands from the repository root in VS Code PowerShell. Kaggle runs one batch retest using free T4 quota. The notebook uses CUDA device 0, the existing Qwen checkpoint and LoRA adapter, and the Phase 13C pipeline. It keeps Kaggle's installed CUDA PyTorch and torchvision builds and records their versions. [Kaggle accelerator options](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

## 1. Sign in and check quota

The CLI has its own local virtual environment. On another Windows machine, use these commands once. Kaggle CLI 2.2.5 also needs `six` in this environment.

```powershell
$kaggleRoot = Join-Path $env:USERPROFILE '.bridgeinspect-tools\kaggle'
.\.venv\Scripts\python.exe -m venv $kaggleRoot
& "$kaggleRoot\Scripts\python.exe" -m pip install --index-url https://pypi.org/simple kaggle==2.2.5 six==1.17.0
```

Use browser OAuth. Sign in and finish authorization directly on Kaggle. The CLI manages its credential cache outside the workspace. Keep passwords, verification codes, and token values out of chat, terminal commands, source files and Git.

```powershell
$kaggleCli = Join-Path $env:USERPROFILE '.bridgeinspect-tools\kaggle\Scripts\kaggle.exe'
& $kaggleCli --version
& $kaggleCli auth login
& $kaggleCli quota
```

The quota command is read-only. A positive GPU balance verifies the account has GPU time. Kaggle assigns a physical GPU when it schedules the approved run, and the notebook verifies CUDA and T4 before model loading. Complete any account verification requested by Kaggle on its site. [Official OAuth and API token methods](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md) · [Kaggle quota command](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/quota.md)

## 2. Prepare the files locally

Copy the completed Phase 12B `training_results.json` and its `adapter_epoch_2` directory from your private Drive run to a local private folder outside the repository. Keep `adapter_config.json` and `adapter_model.safetensors` inside that subdirectory. Locate both original photos and confirm they can be processed on Kaggle. The baseline export is preserved in `outputs/phase13c/original/`. Replace the example input paths below.

```powershell
$kaggleOwner = Read-Host 'Your Kaggle profile slug'
$training = "$env:USERPROFILE\.bridgeinspect-private\phase12b-trained-run"
$photo1 = "$env:USERPROFILE\.bridgeinspect-private\original-photo-1.jpg"
$photo2 = "$env:USERPROFILE\.bridgeinspect-private\original-photo-2.jpg"
$baseline = '.\outputs\phase13c\original\bridge_reports_f98d6028.json'
.\.venv\Scripts\python.exe -m experiments.cloud.phase13c.kaggle_retest stage --owner $kaggleOwner --training-dir $training --baseline $baseline $photo1 $photo2
```

Staging is local. It checks the adapter and matches both photos to the original report hashes. The staging folder under `%USERPROFILE%\.bridgeinspect-private\phase13c-kaggle` has the notebook, the source package, the two photos, the best adapter and its configuration, and the minimum training metadata needed to verify identity. It includes the original export hash and an identity manifest with ordered photo hashes. Prior raw responses, held-out images, credentials and the local database stay local. Review the inventory in `run.json` before approving.

## 3. Submit after permission and approval

The command below authorizes uploading that inventory to a new private Kaggle dataset and running the attached private notebook once. Set `$stage` to the folder printed by the staging command. The notebook requests T4 with a 30-minute cap and uses internet access to retrieve the pinned public Qwen base and runtime dependencies. The CLI checks quota before writing to Kaggle. [Private Kaggle datasets](https://www.kaggle.com/docs/datasets) · [Official kernel metadata fields](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

```powershell
$stage = 'PASTE_THE_STAGE_FOLDER_FROM_THE_PREVIOUS_STEP'
.\.venv\Scripts\python.exe -m experiments.cloud.phase13c.kaggle_retest submit $stage --approved
```

The script waits for the dataset to be ready, submits the notebook, monitors status, and downloads `results/phase13c_kaggle_reports.json`. It validates report provenance and photo hashes. To resume monitoring after notebook submission, run the command below. If submission reports an ambiguous error, check the private notebook identified in `run.json` before attempting another run.

```powershell
.\.venv\Scripts\python.exe -m experiments.cloud.phase13c.kaggle_retest collect $stage
```

Pass the absolute path to the Kaggle export to the existing [local RAG comparison command](phase13c_visual_evidence.md#retest-the-original-photos-in-google-colab). Live website inference still requires the separately configured HTTPS worker.

## Recover from a CPU container on a T4 request

Version 1 returned `enable_gpu: true` and `machine_shape: NvidiaTeslaT4` when pulled from Kaggle. Kaggle recorded `gcr.io/kaggle-images/python` for that version. That repository is Kaggle's CPU-only Python container, and the preflight stopped before Qwen loaded. The submitted metadata let Kaggle choose the container. The available logs do not explain why Kaggle chose the CPU image. [Kaggle accelerator identifiers](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push) · [Official CPU and GPU container repositories](https://github.com/Kaggle/docker-python#docker-python)

### Browser route using the existing private notebook

1. Open the [existing private notebook](https://www.kaggle.com/code/harshavardhandsai/bridgeinspect-phase13c-8838a60c13) and choose **Edit**. Confirm it is private and the **Input** panel still lists `harshavardhandsai/bridgeinspect-phase13c-8838a60c13-inputs`. If needed, attach that existing dataset from your Kaggle account.
2. Use the GPU preflight cell at the top of version 2. If the editor opens version 1 with only the inference cell, add a code cell above it and paste the [GPU preflight script](../../experiments/cloud/phase13c/kaggle_gpu_preflight.py).
3. After approval to start a GPU session, open **Settings → Session options**. Set **Accelerator** to **GPU T4 ×2**, **Environment** to **Latest**, and leave **Internet** on for the pinned public base model and runtime dependencies. Kaggle may restart the interactive session when you change the accelerator. [Kaggle Notebook environment and settings](https://www.kaggle.com/docs/notebooks)
4. Run only the new first cell. Check that `nvidia-smi` lists an NVIDIA T4, PyTorch prints `CUDA available: True`, and the cell prints `T4 CUDA FP16 preflight passed.` If a check fails, stop the session before running the inference cell.
5. In that same verified session, run the existing inference cell once. Download `phase13c_kaggle_reports.json` from the notebook's **Output** panel under `/kaggle/working`, then stop the session. **Save & Run All** starts a separate session. [Kaggle notebook sessions and output](https://www.kaggle.com/docs/notebooks)

### Version 2 outcome

The approved CLI retry reused the private dataset and requested a pinned digest from Kaggle's official GPU image registry. Kaggle again recorded its CPU-only image. The preflight found that `nvidia-smi` was unavailable and PyTorch reported `2.11.0+cpu` with CUDA unavailable. Execution stopped before Qwen loaded and produced no inspection reports. Automated submissions for this retest stopped after version 2. Use the browser route above to verify an interactive T4 session.
