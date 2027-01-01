"""Separate, continued LoRA. Feature names are class codes, never severity measurements."""
from pathlib import Path

from experiments.phase14d.evidence import strict_object
from experiments.phase14e.fusion import assemble
from src.bridge_inspection.vision.inspection import ObservationAttempt

FILE = Path.home() / ".bridgeinspect-private/qwen-evidence-773fac4e/evidence-f16.gguf"
SHA256 = "202d7f216f4c1939ae0dbd2974cb355399079926a57c3aa67d81e3b991ea2f16"

FEATURES = {"crack": "surface_discontinuity", "corrosion": "oxidation_indication",
            "spalling": "concrete_loss", "exposed_reinforcement": "exposed_bar"}
ZONES = ("upper", "middle", "lower")
PROMPT = (
    "Inspect the bridge photograph. Return one JSON object with keys crack, corrosion, "
    "spalling, exposed_reinforcement in that order. Each value must contain status "
    "(yes/no/unknown), feature (surface_discontinuity/oxidation_indication/concrete_loss/"
    "exposed_bar or null), and zone (upper/middle/lower/multiple/unknown or null). "
    "For a visible indication use its corresponding feature and the vertical third "
    "containing the center of its visible region; use multiple when separate regions "
    "have centers in different thirds. If a location is unclear use unknown. "
    "For no or unknown status use null for feature and zone. Do not estimate physical "
    "extent, depth, crack width, severity or safety. Output JSON only."
)


def parse(raw):
    try:
        data = strict_object(raw, FEATURES)
    except (ValueError, TypeError):
        return {}
    valid = {}
    for label, feature in FEATURES.items():
        entry = data[label]
        if not isinstance(entry, dict) or set(entry) != {"status", "feature", "zone"}:
            continue
        if entry["status"] == "yes":
            if entry["feature"] != feature or entry["zone"] not in (*ZONES, "multiple", "unknown"):
                continue
        elif entry["status"] not in ("no", "unknown") or entry["feature"] is not None or entry["zone"] is not None:
            continue
        valid[label] = entry
    return valid


def reconcile(row, vision, raw):
    # A second pass from the same lineage cannot independently confirm a positive.
    valid = parse(raw)
    conflicts = {}
    for label, entry in valid.items():
        item = row["evidence_fusion"][label]
        first, second = item["detector"], entry["status"]
        if (first == "yes" and second == "no") or (first != "yes" and second == "yes"):
            reason = f"Recognition ({first}) and evidence adapter ({second}) disagree. Verify this candidate."
            conflicts[label] = reason
            item.update(state="Uncertain", decision="uncertain", reason=reason, evidence=None)
    missing = sorted(FEATURES.keys() - valid.keys())
    attempts = [a for a in vision.attempts if a.prompt_variant not in {f"evidence_{k}" for k in conflicts}]
    attempts.append(ObservationAttempt("structured_evidence", raw, "fallback" if missing else "parsed",
                                       "Invalid fields: " + ", ".join(missing) if missing else None))
    return assemble(row["survey"], row["evidence_fusion"], attempts), conflicts
