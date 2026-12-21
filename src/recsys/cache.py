"""Disk cache for embeddings, keyed by model name and text hash."""

import hashlib
import json
from pathlib import Path

from recsys.embedder import Embedder


class CachedEmbedder:
    """Embed texts, reading known vectors from disk and computing only the missing ones."""

    def __init__(self, embedder: Embedder, model_name: str, cache_dir: Path):
        self.embedder = embedder
        self.directory = Path(cache_dir) / model_name.replace("/", "__")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = {text: self._read(text) for text in dict.fromkeys(texts)}
        missing = [text for text, vector in vectors.items() if vector is None]
        if missing:
            for text, vector in zip(missing, self.embedder.embed(missing), strict=True):
                self._write(text, vector)
                vectors[text] = vector
        return [vectors[text] for text in texts]

    def _path(self, text: str) -> Path:
        return self.directory / (hashlib.sha256(text.encode("utf-8")).hexdigest() + ".json")

    def _read(self, text: str) -> list[float] | None:
        try:
            return json.loads(self._path(text).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write(self, text: str, vector: list[float]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(text).write_text(json.dumps(vector))
