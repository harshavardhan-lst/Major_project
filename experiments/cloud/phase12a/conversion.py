"""Convert dacl10k polygon annotations to class-specific supervision."""

from experiments.cloud.phase11g_3.assessment import QUESTIONS
from src.bridge_inspection.vision.decomposed import ANSWER_INSTRUCTION

MAPPING = {"Crack": "crack", "ACrack": "crack", "Rust": "corrosion", "Spalling": "spalling",
           "ExposedRebars": "exposed_reinforcement"}
OTHER_DAMAGE = {"Wetspot", "Efflorescence", "Rockpocket", "Hollowareas", "Cavity", "Graffiti",
                "Weathering", "Restformwork", "WConccor"}
OBJECTS = {"Bearing", "EJoint", "Drainage", "PEquipment", "JTape"}
SPALLING_LOOKALIKES = {"Rockpocket", "Hollowareas", "Cavity", "WConccor"}


def annotation_targets(record):
    """Return known Yes/No targets only for intact official labeled records."""
    if record.get("tags") not in (["train"], ["validation"]):
        return None
    polygons = (record.get("semseg_ground_truth_filled") or {}).get("polylines", [])
    classifications = (record.get("multi_ground_truth") or {}).get("classifications", [])
    if not polygons or any(not p.get("closed") or not p.get("filled") or not p.get("points") or
                           any(len(points) < 3 for points in p["points"]) for p in polygons):
        return None
    source = {p.get("label") for p in polygons}
    if source != {item.get("label") for item in classifications} or source - (MAPPING.keys() | OTHER_DAMAGE | OBJECTS):
        return None
    present = {MAPPING[name] for name in source & MAPPING.keys()}
    targets = {name: "Yes" if name in present else "No" for name in QUESTIONS}
    if "spalling" not in present and source & SPALLING_LOOKALIKES:
        targets["spalling"] = None
    return {"source_labels": sorted(source), "other_damage": sorted(source & OTHER_DAMAGE), "targets": targets,
            "no_visible_target_damage": all(answer == "No" for answer in targets.values())}


def question(label):
    return f"{QUESTIONS[label]} {ANSWER_INSTRUCTION}"


def examples(rows):
    """Keep all known questions for each selected photo, including multilabel positives."""
    for row in rows:
        for label, answer in row["targets"].items():
            if answer in {"Yes", "No"}:
                yield {"image_id": row["image_id"], "image_path": row["image_path"], "label": label,
                       "question": question(label), "answer": answer}
