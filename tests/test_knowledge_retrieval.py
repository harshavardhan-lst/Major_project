from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json, render_markdown
from src.bridge_inspection.reporting.reasoning import ground_observation
from src.bridge_inspection.retrieval.knowledge import DEFAULT_CATALOG, KnowledgeRecord, chunk_records, load_catalog
from src.bridge_inspection.retrieval.references import EngineeringReference, RetrievalResult
from src.bridge_inspection.retrieval.retriever import FaissKnowledgeRetriever, build_query
from src.bridge_inspection.retrieval.vector import build_index, open_index
from src.bridge_inspection.synthetic_demo import SYNTHETIC_RESPONSE, SyntheticDemoBackend, create_synthetic_image
from src.bridge_inspection.vision.severity import assess_severity
from src.bridge_inspection.vision.structured import parse_observation


class SyntheticFixtureEmbedder:
    identity = "synthetic/unit-test-vectors"

    def encode(self, texts):
        return np.array([[float("spall" in text.lower()), float("corrosion" in text.lower()),
                          float("spall" not in text.lower() and "corrosion" not in text.lower())]
                         for text in texts], dtype=np.float32)


def fixture(**fields):
    return {
        "source_id": "synthetic-1", "title": "SYNTHETIC fixture", "author": "Unit tests",
        "locator": "Test section A", "category": "guideline", "damage_types": ["spalling"],
        "source_url": "https://example.invalid/synthetic", "verification_status": "verified",
        "usage_terms": "Synthetic testing only.", "provenance": "synthetic",
    } | fields


class KnowledgeTests(unittest.TestCase):
    def test_tag_catalog_preserves_checks_and_does_not_keep_a_vector_index(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            embedder = SyntheticFixtureEmbedder()
            source = KnowledgeRecord(**fixture(text="Synthetic spalling example."))
            build_index(root, [source], embedder, provenance="synthetic")
            catalog = open_index(root, provenance="synthetic", tags_only=True)
            self.assertFalse(hasattr(catalog, "index"))
            self.assertTrue(FaissKnowledgeRetriever(catalog, embedder).tag_only)
            self.assertEqual(catalog.records, open_index(root, provenance="synthetic").records)
            with self.assertRaisesRegex(ValueError, "provenance"):
                open_index(root, tags_only=True)
            pointer = root / "current.json"
            meta = json.loads(pointer.read_bytes())
            pointer.write_text(json.dumps(meta | {"dimension": meta["dimension"]+1}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "vector index"):
                open_index(root, provenance="synthetic", tags_only=True)
            (root / meta["generation"] / "index.faiss").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                open_index(root, provenance="synthetic", tags_only=True)

    def test_catalog_requires_provenance_and_valid_metadata(self):
        genuine = load_catalog(DEFAULT_CATALOG)
        self.assertEqual({item.category for item in genuine}, {"guideline", "general_knowledge", "historical_case"})
        self.assertTrue(all(item.provenance == "authentic" and item.source_url for item in genuine))
        with self.assertRaisesRegex(ValueError, "category"):
            KnowledgeRecord(**fixture(text="Mock text", category="unknown"))
        with self.assertRaisesRegex(ValueError, "year"):
            KnowledgeRecord(**fixture(text="Mock text", year="not a year"))
        with self.assertRaisesRegex(ValueError, "HTTP"):
            KnowledgeRecord(**fixture(text="Mock text", source_url="file:///private/report.pdf"))

    def test_load_markdown_text_structured_json_and_pdf(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.md").write_text("# Test section\nSynthetic spalling note.", encoding="utf-8")
            (root / "two.txt").write_text("Synthetic text note.", encoding="utf-8")
            (root / "three.json").write_text(json.dumps({"text": "Synthetic JSON note."}), encoding="utf-8")
            writer = PdfWriter()
            page = writer.add_blank_page(width=400, height=400)
            some_font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                          NameObject("/Subtype"): NameObject("/Type1"),
                                          NameObject("/BaseFont"): NameObject("/Helvetica")})
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): some_font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 30 40 Td (SYNTHETIC PDF note) Tj ET")
            page[NameObject("/Contents")] = writer._add_object(stream)
            with (root / "four.pdf").open("wb") as output:
                writer.write(output)
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"records": [
                fixture(source_id=f"synthetic-{index}", file=name)
                for index, name in enumerate(("one.md", "two.txt", "three.json", "four.pdf"))
            ]}), encoding="utf-8")
            records = load_catalog(catalog, provenance="synthetic")
            self.assertEqual(len(records), 4)
            self.assertIn("SYNTHETIC PDF note", records[-1].text)
            self.assertEqual(records[-1].locator, "PDF p. 1")
            with self.assertRaisesRegex(ValueError, "separate catalogs"):
                load_catalog(catalog)
            catalog.write_text(json.dumps({"records": [fixture(file="../outside.txt")]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "within the catalog"):
                load_catalog(catalog, provenance="synthetic")
            writer.encrypt("synthetic-fixture-password")
            with (root / "encrypted.pdf").open("wb") as output:
                writer.write(output)
            catalog.write_text(json.dumps({"records": [fixture(file="encrypted.pdf")]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "authorized text export"):
                load_catalog(catalog, provenance="synthetic")

    def test_chunking_deduplicates_and_skips_unverified_sources(self):
        source = KnowledgeRecord(**fixture(text="one two three four five six"))
        chunks = chunk_records([source, source, replace(source, verification_status="unverified")], 4, 2)
        self.assertEqual([chunk.text for chunk in chunks], ["one two three four", "three four five six"])
        with self.assertRaisesRegex(ValueError, "Conflicting text"):
            chunk_records([source, replace(source, text="different")], 4, 2)

    def test_persistent_index_filters_similarity_and_scoped_damage(self):
        embedder = SyntheticFixtureEmbedder()
        observation = parse_observation(SYNTHETIC_RESPONSE)
        severity = assess_severity(observation)
        sources = [
            KnowledgeRecord(**fixture(text="Synthetic spalling example.")),
            KnowledgeRecord(**fixture(source_id="synthetic-2", text="Synthetic corrosion example.", damage_types=["corrosion"])),
        ]
        with TemporaryDirectory() as directory:
            pointer = Path(directory)
            with self.assertRaisesRegex(ValueError, "provenance"):
                build_index(pointer, sources, embedder)
            metadata = build_index(pointer, sources, embedder, provenance="synthetic")
            self.assertEqual(metadata["record_count"], 2)
            with self.assertRaises(ValueError):
                open_index(pointer)
            index = open_index(pointer, provenance="synthetic")
            retriever = FaissKnowledgeRetriever(index, embedder)
            result = retriever.retrieve(observation, severity)
            self.assertEqual(result.status, "retrieved")
            self.assertEqual(len(result.references), 1)
            self.assertEqual(result.references[0].source_id, "synthetic-1")
            self.assertEqual(result.references[0].similarity_score, 1)
            unscoped = parse_observation(SYNTHETIC_RESPONSE.replace("spalling", "crack").replace("chipped concrete", "cracking"))
            self.assertEqual(retriever.retrieve(unscoped, severity).status, "no_matches")
            self.assertIn("shallow", build_query(observation, severity))
            self.assertEqual(FaissKnowledgeRetriever(None, embedder).retrieve(observation, severity).status, "unavailable")
            with self.assertRaises(FileExistsError):
                build_index(pointer, sources, embedder, provenance="synthetic")
            build_index(pointer, sources, embedder, provenance="synthetic", rebuild=True)
            self.assertEqual(open_index(pointer, provenance="synthetic").metadata["record_count"], 2)


class EvidenceTests(unittest.TestCase):
    def test_reasoning_links_only_actual_sources_and_preserves_uncertainty(self):
        raw = parse_observation("bad mock response")
        absent = ground_observation(raw, RetrievalResult("no_matches", "No matches."))
        self.assertEqual(absent.status, "insufficient_evidence")
        self.assertEqual(absent.links, ())
        self.assertTrue(any("remains uncertain" in issue for issue in absent.cautions))
        first = EngineeringReference("Synthetic report A", "https://example.invalid/a", "Fixture 1",
                                     source_id="synthetic-a", category="historical_case",
                                     review_topic="synthetic topic", review_position="one", provenance="synthetic")
        second = replace(first, source_id="synthetic-b", review_position="two")
        conflict = ground_observation(raw, RetrievalResult("retrieved", "Fixture only.", (first, second)))
        self.assertEqual(conflict.status, "conflicting_context")
        self.assertEqual([link.source_id for link in conflict.links], ["synthetic-a", "synthetic-b"])
        self.assertTrue(any("Synthetic source material" in issue for issue in conflict.cautions))

    def test_synthetic_pipeline_keeps_retrieval_separate_and_severity_unchanged(self):
        class FixtureRetriever:
            def retrieve(self, observation, severity):
                return RetrievalResult("retrieved", "Fixture only.", (EngineeringReference(
                    "SYNTHETIC test reference", "https://example.invalid/synthetic", "Fixture section",
                    source_id="synthetic-rag", category="guideline", excerpt="Synthetic invented text for a test.",
                    damage_types=("corrosion",), provenance="synthetic",
                ),))

        with TemporaryDirectory() as directory:
            image = Path(directory) / "synthetic.png"
            create_synthetic_image(image)
            report = InspectionPipeline(SyntheticDemoBackend(), retriever=FixtureRetriever()).inspect(image)
        result = json.loads(render_json(report))
        self.assertEqual(result["visual_severity"]["level"], "Low")
        self.assertIn("shallow chipped concrete", result["visual_severity"]["supporting_visible_evidence"])
        self.assertEqual(result["vision"]["observation"]["damage_types"], ["spalling"])
        self.assertEqual(result["reasoning"]["links"][0]["shared_damage_types"], [])
        self.assertIn("SYNTHETIC DEMONSTRATION", render_markdown(report))
        self.assertIn("Catalog excerpt", render_markdown(report))
