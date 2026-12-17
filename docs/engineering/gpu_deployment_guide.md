# GPU runtime and Colab pilot

Phase 11G executed the pinned Qwen3-VL-2B-Instruct model in FP16 on a Tesla T4. It loaded in 40.209 seconds, reached approximately 4.18 GiB of peak allocated GPU memory, and returned two responses that failed the original semantic checks. Phase 11G.1 changes the observation format and leaves the model, precision, input size, decoding and memory guards at their verified settings. [Capture and parser analysis](vision_output_refinement.md)

Use a GPU assigned through existing Colab access. Before loading the worker needs 7 GiB free and before each generation it needs 1.5 GiB free. The notebook checks CUDA, FP16 and model APIs. The pinned Colab dependency set uses PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 and Transformers 5.24.1. If the assigned runtime cannot supply a compatible environment or a GPU, leave validation pending or retry another time under the standard allocation rules. [Colab resource limits and usage rules](https://research.google.com/colaboratory/faq.html)

Run the [four-image notebook](../../experiments/cloud/phase11g_1/phase11g_1_colab.ipynb) using the [upload and evaluation instructions](vision_output_refinement.md#run-the-hosted-pilot). The worker listens on loopback inside the notebook with a temporary token. Export the JSON to compare it locally with the separate reference file. The original Phase 11G notebook and package remain historical artifacts under `experiments/cloud/phase11g/`.

The dacl10k images are attributed in the ZIP for non-commercial academic use. Keep uploaded images and exported results in approved private storage. [Dataset source and credit](https://github.com/phiyodr/dacl10k-toolkit#-data) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

For the separate two-image dashboard workflow, use an approved private HTTPS GPU worker only when an existing compatible host is available at no additional cost. Pair the Phase 11G.1 client and worker to support the same prompt selectors. Paid deployment proposals are outside the current project scope. [Live dashboard verification](live_inference_verification.md)
