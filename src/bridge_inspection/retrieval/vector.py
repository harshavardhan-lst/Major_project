"""CPU embeddings and a versioned, local FAISS cosine index."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock
from typing import Protocol
from uuid import uuid4

import numpy as np

from ..timing import measure
from .knowledge import KnowledgeRecord

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = (
    "model.safetensors", "config.json", "modules.json", "config_sentence_transformers.json",
    "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.txt", "1_Pooling/config.json",
)
DEFAULT_CACHE = Path(".cache/knowledge_embeddings")
DEFAULT_INDEX = Path("outputs/knowledge_index")


class Embedder(Protocol):
    identity: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class EmbeddingMemoryError(RuntimeError):
    """Available memory is below the existing MiniLM load guard."""


class MiniLMEmbedder:
    identity = f"{MODEL_NAME}@{MODEL_REVISION}"

    def __init__(self, cache: Path = DEFAULT_CACHE, *, allow_download: bool = False):
        self.cache, self.allow_download = cache, allow_download
        self.model = None
        self.lock = Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            if self.model is None:
                import psutil

                if psutil.virtual_memory().available < 2 * 2**30:
                    raise EmbeddingMemoryError("At least 2 GiB free system RAM is required before loading MiniLM.")
                from huggingface_hub import snapshot_download
                from sentence_transformers import SentenceTransformer

                directory = snapshot_download(
                    MODEL_NAME, revision=MODEL_REVISION, cache_dir=self.cache, allow_patterns=MODEL_FILES,
                    local_files_only=not self.allow_download, token=False, max_workers=2,
                )
                self.model = SentenceTransformer(
                    directory, device="cpu", trust_remote_code=False, local_files_only=True,
                    model_kwargs={"use_safetensors": True},
                )
            return self.model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)


def _unit_vectors(embedder: Embedder, texts: list[str]) -> np.ndarray:
    vectors = np.ascontiguousarray(embedder.encode(texts), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite matrix with one row per text.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding contains a zero vector.")
    return vectors / norms


class VectorIndex:
    def __init__(self, index, records: list[KnowledgeRecord], metadata: dict):
        self.index, self.records, self.metadata = index, records, metadata

    def _query_vector(self, question: str, embedder: Embedder) -> np.ndarray:
        if embedder.identity != self.metadata["embedding_model"]:
            raise ValueError("Query and index embedding models differ.")
        with measure("query_embedding"):
            query = _unit_vectors(embedder, [question])
        if query.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension differs from the index.")
        return query

    def warmup(self, embedder: Embedder):
        self._query_vector("Visual bridge inspection engineering reference", embedder)

    def search(self, question: str, embedder: Embedder) -> list[tuple[KnowledgeRecord, float]]:
        query = self._query_vector(question, embedder)
        with measure("faiss_search"):
            scores, indexes = self.index.search(query, len(self.records))
        return [(self.records[index], max(-1.0, min(1.0, float(score))))
                for index, score in zip(indexes[0], scores[0]) if index >= 0]


def build_index(
    root: Path, records: list[KnowledgeRecord], embedder: Embedder, *,
    provenance: str = "authentic", words: int = 140, overlap: int = 25, rebuild: bool = False,
) -> dict:
    import faiss
    from dataclasses import asdict
    from .knowledge import chunk_records

    pointer = root / "current.json"
    if pointer.exists() and not rebuild:
        raise FileExistsError("Index exists. Use rebuild to publish a new generation.")
    if provenance not in {"authentic", "synthetic"} or any(record.provenance != provenance for record in records):
        raise ValueError("Index contains mixed or unexpected knowledge provenance.")
    chunks = chunk_records(records, words, overlap)
    if not chunks:
        raise ValueError("No verified text is available for indexing.")
    vectors = _unit_vectors(embedder, [record.text for record in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    generation = uuid4().hex
    directory = root / generation
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "version": 1, "embedding_model": embedder.identity, "provenance": provenance,
        "record_count": len(chunks), "source_count": len({record.source_id for record in chunks}),
        "categories": sorted({record.category for record in chunks}),
        "dimension": int(index.d), "chunk_words": words, "overlap_words": overlap,
    }
    binary = faiss.serialize_index(index).tobytes()
    catalog = json.dumps([asdict(record) for record in chunks], ensure_ascii=False).encode("utf-8")
    (directory / "index.faiss").write_bytes(binary)
    (directory / "records.json").write_bytes(catalog)
    pending = root / f".{generation}.json"
    pending.write_text(json.dumps(metadata | {
        "generation": generation, "index_sha256": sha256(binary).hexdigest(),
        "records_sha256": sha256(catalog).hexdigest(),
    }), encoding="utf-8")
    pending.replace(pointer)
    return metadata


@dataclass
class TagCatalog:
    records: list[KnowledgeRecord]
    metadata: dict


def _isolated_shape(binary: bytes):
    """Validate the exact checked bytes, releasing FAISS before CPU model startup."""
    import subprocess
    import sys

    script = """
import sys, faiss, numpy as np
index = faiss.deserialize_index(np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8).copy())
print(index.ntotal, index.d)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], input=binary, capture_output=True,
        timeout=30, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    count, dimension = result.stdout.split()
    return int(count), int(dimension)


def open_index(root: Path, *, provenance: str = "authentic", tags_only=False) -> VectorIndex | TagCatalog:

    metadata = json.loads((root / "current.json").read_text(encoding="utf-8"))
    if metadata["version"] != 1 or metadata["provenance"] != provenance:
        raise ValueError("Unrecognized or incompatible knowledge index provenance.")
    if not re.fullmatch(r"[0-9a-f]{32}", metadata["generation"]):
        raise ValueError("Invalid knowledge index generation.")
    directory = root / metadata["generation"]
    binary, catalog = ((directory / filename).read_bytes() for filename in ("index.faiss", "records.json"))
    if (sha256(binary).hexdigest(), sha256(catalog).hexdigest()) != (metadata["index_sha256"], metadata["records_sha256"]):
        raise ValueError("Knowledge index checksum mismatch.")
    records = [KnowledgeRecord(**(item | {"damage_types": tuple(item["damage_types"])})) for item in json.loads(catalog)]
    if any(record.provenance != provenance or record.verification_status != "verified" for record in records):
        raise ValueError("Knowledge metadata does not match declared provenance.")
    if tags_only:
        shape = _isolated_shape(binary)
    else:
        import faiss
        index = faiss.deserialize_index(np.frombuffer(binary, dtype=np.uint8).copy())
        shape = (index.ntotal, index.d)
    if shape != (len(records), metadata["dimension"]) or len(records) != metadata["record_count"]:
        raise ValueError("Knowledge metadata does not match the vector index.")
    if tags_only:
        return TagCatalog(records, metadata)
    return VectorIndex(index, records, metadata)
