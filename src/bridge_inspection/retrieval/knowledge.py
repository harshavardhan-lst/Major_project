"""Read explicitly cataloged engineering knowledge and prepare section-aware chunks."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlparse

DEFAULT_CATALOG = Path(__file__).with_name("seed") / "catalog.json"
CATEGORIES = {"guideline", "historical_case", "general_knowledge"}
DAMAGE_TYPES = {"crack", "corrosion", "spalling", "exposed_reinforcement"}


@dataclass(frozen=True)
class KnowledgeRecord:
    source_id: str
    title: str
    author: str
    locator: str
    category: str
    text: str
    verification_status: str
    usage_terms: str
    year: int | None = None
    source_url: str | None = None
    document_ref: str | None = None
    damage_types: tuple[str, ...] = ()
    provenance: str = "authentic"
    review_topic: str | None = None
    review_position: str | None = None

    def __post_init__(self):
        required = (self.source_id, self.title, self.author, self.locator, self.text, self.usage_terms)
        if any(not isinstance(value, str) or not value.strip() for value in required):
            raise ValueError("Knowledge records require source ID, title, author, locator, text and usage terms.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", self.source_id):
            raise ValueError("Invalid knowledge source ID.")
        if self.category not in CATEGORIES or not set(self.damage_types) <= DAMAGE_TYPES:
            raise ValueError("Unknown knowledge category or damage type.")
        if self.verification_status not in {"verified", "unverified"} or self.provenance not in {"authentic", "synthetic"}:
            raise ValueError("Invalid knowledge verification status or provenance.")
        if self.year is not None and (type(self.year) is not int or not 1000 <= self.year <= 9999):
            raise ValueError("Publication year must be a four-digit integer.")
        if not (self.source_url or self.document_ref):
            raise ValueError("A source URL or catalog-local reference is required.")
        if self.source_url:
            url = urlparse(self.source_url)
            if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
                raise ValueError("Source URLs must use HTTP(S) without credentials.")
        if self.document_ref and (Path(self.document_ref).is_absolute() or ".." in Path(self.document_ref).parts
                                  or ":" in self.document_ref):
            raise ValueError("Use a catalog-relative document reference.")
        if bool(self.review_topic) != bool(self.review_position):
            raise ValueError("Conflict review requires both topic and position.")


def _extract(path: Path, locator: str | None, pages: list[int] | None) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PdfReadError

        try:
            reader = PdfReader(path)
        except (DependencyError, PdfReadError) as exc:
            raise ValueError("PDF could not be opened. Supply an authorized text export or verified excerpt.") from exc
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs require an authorized text export or verified excerpt.")
        selections = list(range(1, len(reader.pages) + 1)) if pages is None else pages
        if not selections or any(type(n) is not int or not 1 <= n <= len(reader.pages) for n in selections):
            raise ValueError("PDF page selection is out of range.")
        entries = [(f"PDF p. {n}", reader.pages[n - 1].extract_text() or "") for n in selections]
        entries = [(label, text) for label, text in entries if text.strip()]
        if not entries:
            raise ValueError("Selected PDF pages contain no extractable text. Supply a verified transcription.")
        return entries
    if pages is not None or not locator:
        raise ValueError("Text documents require a locator. Page selection applies to PDF only.")
    raw = path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        raw = json.loads(raw)["text"]
    elif suffix not in {".md", ".txt"}:
        raise ValueError("Expected Markdown, text, JSON, or text-based PDF.")
    return [(locator, raw)]


def load_catalog(path: Path, *, provenance: str = "authentic") -> list[KnowledgeRecord]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data.get("records"), list):
        raise ValueError("Catalog must contain a records array.")
    root = path.parent.resolve()
    records = []
    for entry in data["records"]:
        values = dict(entry)
        locator = values.pop("locator", None)
        filename = values.pop("file", None)
        pages = values.pop("pages", None)
        inline = values.pop("text", None)
        if filename:
            input_path = (root / filename).resolve()
            if inline is not None or not input_path.is_relative_to(root):
                raise ValueError("Use one text source within the catalog directory.")
            values.setdefault("document_ref", filename)
            sections = _extract(input_path, locator, pages)
        else:
            if pages is not None:
                raise ValueError("PDF page selection requires a local file.")
            sections = [(locator, inline)]
        labels = values.get("damage_types", ())
        if not isinstance(labels, (list, tuple)) or any(not isinstance(label, str) for label in labels):
            raise ValueError("Damage types must be a list of identifiers.")
        values["damage_types"] = tuple(labels)
        for label, text in sections:
            record = KnowledgeRecord(locator=label, text=text, **values)
            if record.provenance != provenance:
                raise ValueError("Authentic and synthetic knowledge require separate catalogs and indexes.")
            records.append(record)
    return records


def chunk_records(records: list[KnowledgeRecord], words: int, overlap: int) -> list[KnowledgeRecord]:
    if not 1 <= words <= 220 or not 0 <= overlap < words:
        raise ValueError("Use 1–220 words per chunk and overlap smaller than the chunk.")
    chunks, identities, seen = [], {}, set()
    for record in records:
        if record.verification_status != "verified":
            continue
        tokens = record.text.split()
        fingerprint = sha256(" ".join(tokens).casefold().encode()).hexdigest()
        key = (record.source_id, record.locator)
        if identities.setdefault(key, fingerprint) != fingerprint:
            raise ValueError(f"Conflicting text for source section {key}.")
        for start in range(0, len(tokens), words - overlap):
            text = " ".join(tokens[start:start + words])
            normalized = text.casefold()
            if normalized not in seen:
                seen.add(normalized)
                chunks.append(replace(record, text=text))
            if start + words >= len(tokens):
                break
    return chunks
