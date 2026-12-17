"""Retrieve current engineering context for already-authorized report snapshots."""

from dataclasses import asdict

from src.bridge_inspection.reporting.comparison import compare_inspections
from src.bridge_inspection.reporting.reasoning import ground_observation
from src.bridge_inspection.retrieval.references import RetrievalResult

from .schemas import Report


def compare_saved(first: dict, second: dict, retriever) -> dict:
    reports = []
    for snapshot in (first, second):
        report = Report.model_validate(snapshot)
        observation = report.vision.observation
        if report.run_kind == "synthetic":
            retrieval = RetrievalResult("synthetic", "Synthetic fixtures are excluded from engineering retrieval.")
        elif retriever is None:
            retrieval = RetrievalResult("unavailable", "Engineering retrieval is unavailable.")
        else:
            retrieval = retriever.retrieve(observation, report.visual_severity)
        reports.append(snapshot | {
            "reference_status": retrieval.status,
            "retrieved_engineering_references": [asdict(reference) for reference in retrieval.references],
            "reasoning": asdict(ground_observation(observation, retrieval)),
        })
    return compare_inspections(*reports)
