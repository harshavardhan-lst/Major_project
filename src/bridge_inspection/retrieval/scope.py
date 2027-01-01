"""Scope of the four curated field protocols. No ranking or damage inference."""
import re

PROTOCOLS = {
    "fhwa-ltbp-concrete-cracks": ("FLD-DC-VIC-005", "concrete"),
    "fhwa-ltbp-structural-concrete-spalls": ("FLD-DC-VIC-004", "member"),
    "fhwa-ltbp-deck-spalls": ("FLD-DC-VIC-003", "deck"),
    "fhwa-ltbp-steel-corrosion": ("FLD-DC-VIS-002", "steel"),
}


def component_scope(component):
    text = (component or "").lower()
    if re.search(r"\b(possible|possibly|unknown|uncertain|or|timber|masonry|wooden)\b", text):
        return None
    deck = re.search(r"\bdeck\b", text)
    member = re.search(r"\b(column|pier|pillar|abutment|beam|girder|wall|footing)\b", text)
    if deck and member:
        return None
    if "steel" in text:
        if "concrete" in text or deck:
            return None
        return "steel" if re.search(r"\b(beam|girder|truss|superstructure)\b", text) else None
    if deck:
        return "deck"
    if member:
        return "member"
    return "concrete" if "concrete" in text else None


def applicable(source_id, component):
    _, kind = PROTOCOLS[source_id]
    scope = component_scope(component)
    return kind == scope or (kind == "concrete" and scope in ("member", "deck"))
