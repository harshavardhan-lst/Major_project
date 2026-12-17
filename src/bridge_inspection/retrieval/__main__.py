"""Build, rebuild, or inspect the project knowledge index."""

import argparse
import json
from pathlib import Path
import sys

from .knowledge import DEFAULT_CATALOG, load_catalog
from .vector import DEFAULT_CACHE, DEFAULT_INDEX, MiniLMEmbedder, build_index, open_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("build", "rebuild", "inspect"))
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--catalog", action="append", type=Path, default=[])
    parser.add_argument("--chunk-words", type=int, default=140)
    parser.add_argument("--overlap-words", type=int, default=25)
    parser.add_argument("--allow-embedding-download", action="store_true")
    args = parser.parse_args()
    try:
        if args.operation == "inspect":
            result = open_index(args.index_dir).metadata
        else:
            paths = [DEFAULT_CATALOG, *args.catalog]
            records = [item for path in paths for item in load_catalog(path)]
            result = build_index(
                args.index_dir, records, MiniLMEmbedder(args.cache_dir, allow_download=args.allow_embedding_download),
                words=args.chunk_words, overlap=args.overlap_words, rebuild=args.operation == "rebuild",
            )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Knowledge index: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
