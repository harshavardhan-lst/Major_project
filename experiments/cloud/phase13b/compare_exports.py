"""Compare two trusted Phase 12B Colab photo exports using local CPU retrieval."""

import argparse
import re
from pathlib import Path

from backend.comparison import compare_saved
from experiments.cloud.phase12a.prepare import read_json, write_json
from src.bridge_inspection.retrieval.retriever import FaissKnowledgeRetriever
from src.bridge_inspection.retrieval.vector import MiniLMEmbedder, open_index
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC


def run(export, output, *, index, cache, expected_sha256):
    if output.exists():
        raise FileExistsError("Choose a fresh comparison output file.")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Enter the independently verified adapter SHA-256.")
    reports = read_json(export)["reports"]
    if len(reports) != 2 or any(
        report.get("run_kind") != "model" or report.get("adapter_sha256") != expected_sha256
        or report.get("model") != {"name": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision}
        or not re.fullmatch(r"[0-9a-f]{64}", report.get("image_sha256") or "")
        for report in reports
    ):
        raise ValueError("Expected two real Phase 12B reports from the selected base and adapter.")
    try:
        retriever = FaissKnowledgeRetriever(open_index(index), MiniLMEmbedder(cache))
    except (OSError, RuntimeError, ImportError, ValueError):
        retriever = None
    comparison = compare_saved(*reports, retriever)
    write_json(output, {"workflow": "manual_colab_export_and_local_rag", "adapter_sha256": expected_sha256,
                        "comparison": comparison})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--index", type=Path, default=Path("outputs/knowledge_index"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/knowledge_embeddings"))
    args = parser.parse_args()
    run(args.export, args.output, index=args.index, cache=args.cache, expected_sha256=args.adapter_sha256)
