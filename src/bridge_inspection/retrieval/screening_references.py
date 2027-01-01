"""Presentation-only fallback for the default photo-screening report.

Uses the project's verified seed catalog, without altering formal retrieval,
scores, grade gates, or saved inspection records.
"""
from copy import deepcopy
from pathlib import Path
from collections.abc import Mapping
from urllib.parse import urlsplit
import json
import re
from .scope import PROTOCOLS, applicable, component_scope

SCOPES = {
    "concrete": "Concrete elements only",
    "member": "Concrete superstructure or substructure members only",
    "deck": "Concrete decks only",
    "steel": "Steel superstructure only",
}


def load_seed_catalog():
    """Load only the packaged, reviewed source catalog."""
    try:
        catalog = json.loads((Path(__file__).parent / "seed" / "catalog.json").read_text(encoding="utf-8"))
        records = catalog["records"]
        return records if isinstance(records, list) else []
    except (OSError, ValueError, KeyError, TypeError):
        # The comparison remains usable even if the packaged catalog is missing.
        return []


def _valid(record):
    if not isinstance(record, Mapping):
        return False
    try:
        url = urlsplit(record.get("source_url") or "")
    except (ValueError, TypeError, AttributeError):
        return False
    return (record.get("source_id") in PROTOCOLS
            and record.get("verification_status") == "verified"
            and record.get("category") == "guideline"
            and url.scheme == "https" and url.netloc == "www.fhwa.dot.gov"
            and isinstance(record.get("damage_types"), list)
            and bool(record.get("text") and record.get("locator") and record.get("title")))


def _compatible_topic(kind, component):
    """Reject explicit incompatibility even when component_scope is unknown."""
    t = (component or "").lower()
    if re.search(r"\b(timber|wood|wooden|masonry)\b", t):
        return False
    if "steel" in t and "concrete" not in t and kind != "steel":
        return False
    if "concrete" in t and "steel" not in t and kind == "steel":
        return False
    if kind == "steel" and re.search(r"\b(piles?|h-piles?|substructure|piers?|abutments?|footings?)\b", t):
        return False
    return True


def augment_photo_references(photo, report, records):
    """Return new display references; leave the score and inputs unchanged."""
    out = deepcopy(photo)
    supported = set(out["supported"])
    refs = out["references"]
    component = (report.get("vision") or {}).get("observation", {}).get("bridge_component")
    component = component if isinstance(component, str) else None
    covered = set()
    seen = set()
    for r in refs:
        covered.update(supported.intersection(r.get("damage_types", [])))
        seen.add((r.get("url"), r.get("locator")))
        r["reference_scope"] = "Existing retrieval"
        r["scope_note"] = "See the protocol for its component and material scope."
    missing = supported - covered
    if not missing:
        return out
    scope = component_scope(component)
    # Sort the catalog by exact component match first; do not assume that a
    # general topic link is applicable to the actual structure.
    candidates = [r for r in records if _valid(r)]
    candidates.sort(key=lambda r: (not applicable(r["source_id"], component), r["source_id"]))
    for record in candidates:
        sid = record["source_id"]
        _, kind = PROTOCOLS[sid]
        matched = missing.intersection(record.get("damage_types", []))
        key = (record["source_url"], record["locator"])
        if not matched or key in seen:
            continue
        exact = applicable(sid, component)
        if not exact and (scope is not None or not _compatible_topic(kind, component)):
            continue
        refs.append({
            "title": record["title"], "url": record["source_url"],
            "locator": record["locator"], "excerpt": record["text"],
            "damage_types": sorted(supported.intersection(record["damage_types"])),
            "reference_scope": "Component-matched catalog guidance" if exact else "General topic reference",
            "scope_note": SCOPES[kind] + (
                "; component applicability has not been established from the photograph."
                if not exact else "; applicability depends on actual component and material."
            ),
        })
        seen.add(key)
        # With an unknown component, offer deck and member alternatives if
        # both could be relevant, without claiming either applies.
        if exact:
            missing -= matched
    return out


def add_screening_references(result, report_a, report_b, *, records=None):
    """Enhance only the two reference lists in the authenticated comparison."""
    records = list(load_seed_catalog() if records is None else records)
    out = deepcopy(result)
    for side, report in (("A", report_a), ("B", report_b)):
        out[side] = augment_photo_references(out[side], report, records)
    return out
