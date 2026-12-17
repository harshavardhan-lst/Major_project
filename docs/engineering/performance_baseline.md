# Performance baseline

Audit date 10 December 2026. All requests ran on loopback against the existing synthetic FastAPI pipeline. Each process used a fresh temporary SQLite database. Inputs were the local `spalling.jpg`, `crack.jpg`, and `corrosion.jpg` samples. The service validates the upload and produces observations from its generated test fixture. No Qwen or SmolVLM ran locally.

## Main finding

The first indexed request spent **30,491 of 30,668 ms in retrieval (99.4%)**. The two lazy Hugging Face and Sentence Transformers imports accounted for 29,636 ms. MiniLM construction took 727 ms, the disk cache lookup took 6.4 ms, and the first embedding took 119 ms. The model was available from its pinned offline cache.

Synthetic generation took about 0.003 ms. Warm requests reused the loaded MiniLM instance. A fresh process configured with a missing index completed the first upload in 97 ms. This isolates the long wait to cold retrieval initialization on the inspected path. The exact duration can vary with available memory, filesystem cache, and other processes.

## Timing measurements

| Metric | Indexed startup / first upload | Indexed warm 1 | Indexed warm 2 | Missing-index first upload |
| --- | ---: | ---: | ---: | ---: |
| Process startup to listening, including audited imports | 6,775.9 ms | — | — | 1,588.3 ms |
| Application imports within startup | 5,958.8 ms | — | — | 1,321.1 ms |
| FAISS index open during startup | 429.6 ms | — | — | 127.5 ms failed open, including FAISS import |
| Database initialization | 42.4 ms | — | — | 38.1 ms |
| Synthetic vision backend configuration | 0.005 ms | — | — | 0.007 ms |
| HTTP POST round trip | **30,667.6 ms** | **63.2 ms** | **73.3 ms** | **97.0 ms** |
| Multipart parse | 0.780 ms | 0.627 ms | 1.241 ms | 0.897 ms |
| Upload image validation and decode | 91.9 ms | 5.4 ms | 5.4 ms | 20.8 ms |
| Synthetic image creation | 23.6 ms | 6.5 ms | 6.9 ms | 8.0 ms |
| Pipeline image preprocessing | 2.99 ms | 3.46 ms | 3.03 ms | 3.52 ms |
| Synthetic observation generation | 0.003 ms | 0.004 ms | 0.003 ms | 0.003 ms |
| Lazy Hugging Face import | 2,013.8 ms | — | — | — |
| Lazy Sentence Transformers import | 27,622.5 ms | — | — | — |
| Local model cache lookup | 6.40 ms | — | — | — |
| MiniLM constructor | 726.8 ms | — | — | — |
| Embedding generation | 118.71 ms | 26.50 ms | 25.15 ms | — |
| FAISS search | 1.624 ms | 0.047 ms | 0.048 ms | — |
| Retrieval, including embedding | 30,490.9 ms | 26.80 ms | 25.44 ms | 0.006 ms |
| Severity rules | 0.088 ms | 0.098 ms | 0.076 ms | 0.086 ms |
| Evidence reasoning | 0.008 ms | 0.008 ms | 0.009 ms | 0.006 ms |
| Report data assembly, including provenance replacement | 0.015 ms | 0.013 ms | 0.013 ms | 0.016 ms |
| Report JSON and Markdown rendering, combined | 0.763 ms | 0.530 ms | 0.569 ms | 0.798 ms |
| SQLite write path, including connection and commit | 10.90 ms | 9.30 ms | 20.95 ms | 22.47 ms |
| FastAPI response model processing | 5.94 ms | 0.59 ms | 0.58 ms | 0.75 ms |

The missing-index control's two subsequent requests took 52.1 and 45.9 ms. Recorded spans are inclusive and overlap. Multipart time includes the parser's read of the HTTP body. A separate isolated wire-transfer measurement was outside the scope of this loopback run. FastAPI's instrumented response step includes validation and its model serialization path. The final ASGI send was not isolated. The startup numbers include library imports and socket readiness within the diagnostic process. The cases ran in sequence, so OS cache conditions differed between the processes.

## Browser and report size

One warm Chrome run exercised the production React build served by the same loopback audit process. Selection to preview took **66.4 ms**. Clicking Analyze Bridge to a visible report took **294 ms**, including the **80.5 ms** POST and the **14.1 ms** detail GET. The remaining time includes browser scheduling, navigation, parsing, and rendering. The audit did not isolate pure React paint time. The browser made one POST and reported zero page errors. There was no indication that the frontend caused the observed 30-second cold wait.

The three indexed synthetic POSTs returned **2,622 bytes** each. The Markdown downloads with a pending review were **2,075 bytes** and **280 whitespace-delimited words** each. These fixtures produced zero matched sources. The report repeats evidence, justification, and empty-retrieval context across sections. Report length is a readability issue in this sample. JSON and Markdown serialization took under 1 ms combined per upload. Reports with retrieved excerpts, long model outputs, and review notes may be longer and were not sized in this profiler run.

## Memory and CPU

- Windows 11 Home, Python 3.11.9 x64 on the Intel i7-12650H with 10 physical cores and 16 logical CPUs. OS inventory initially reported 2.69 GiB available RAM. The indexed process began with 3.08 GiB available.
- Python working set was about **81 MiB at indexed startup**, **547 MiB after the cold upload**, and **554 MiB at the largest sampled request value**. The missing-index control peaked at about **89 MiB**. Python private bytes rose from about 215 MiB at indexed startup to 722 MiB after the first upload.
- Lowest system available RAM during the indexed cold request was about **2.72 GiB**. The existing 2 GiB pre-initialization guard remained in force and did not trip.
- The indexed cold request used **19.52 process CPU-seconds** over 30.67 wall seconds, averaging about 0.64 of one logical CPU across that window. This is a process-level average. A native call breakdown, instantaneous peak utilization, and browser process memory were not profiled.
- One index load and one model constructor were observed in the indexed process. No index reload or model reinitialization occurred during the warm requests or browser check. Small RSS growth over three requests cannot establish a memory leak. Multi-worker duplication and long-run behavior were not measured.

## Reproduction

Run from the project root with the current application build and existing cache.

```powershell
.\.venv\Scripts\python.exe -u .\docs\engineering\tools\profile_inspections.py --browser --output outputs/engineering-audit/index.json
.\.venv\Scripts\python.exe -u .\docs\engineering\tools\profile_inspections.py --no-index --output outputs/engineering-audit/no-index.json
```

The browser flag uses the existing Playwright installation under `outputs/phase10-browser/` and the installed Chrome. Use a fresh output name each run. The audit captured `20261210-071228-index.json` and `20261210-071228-no-index.json` under the ignored `outputs/engineering-audit/` directory. Process-local timing wrappers did not modify the production application or its database. See PERF-01, PERF-02, WEB-01, and REP-01 in the [backlog](improvement_backlog.md).
