from __future__ import annotations

import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .serialization import dump_artifact, load_artifact, sha256_bytes

_STORE_FORMAT = 3


class CacheConflictError(RuntimeError):
    pass


@dataclass
class StoredArtifact:
    value: object
    artifact_id: str
    provenance: dict


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.entries = self.root / "entries"
        self.entries.mkdir(parents=True, exist_ok=True)
        self.reset_counters()

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0
        self.bytes_written = 0

    def _path(self, cache_key: str, run_id: str | None = None) -> Path:
        if run_id is None:
            return self.entries / f"{cache_key}.cache"
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("Invalid run-isolated storage identifier")
        return self.root / "runs" / run_id / "entries" / f"{cache_key}.cache"

    def _decode(self, path: Path, cache_key: str) -> StoredArtifact:
        raw = path.read_bytes()
        envelope = pickle.loads(raw)
        if envelope.get("format") != _STORE_FORMAT or envelope.get("cache_key") != cache_key:
            raise ValueError(f"Invalid cache envelope: {path}")
        artifact_data = envelope["artifact"]
        if sha256_bytes(artifact_data) != envelope["artifact_id"]:
            raise ValueError(f"Artifact digest mismatch: {path}")
        return StoredArtifact(load_artifact(artifact_data), envelope["artifact_id"], envelope["provenance"])

    def load(self, cache_key: str) -> StoredArtifact | None:
        path = self._path(cache_key)
        if not path.exists():
            self.misses += 1
            return None
        stored = self._decode(path, cache_key)
        self.hits += 1
        self.bytes_read += path.stat().st_size
        return stored

    def put(self, cache_key: str, value: object, provenance: dict,
            run_id: str | None = None) -> StoredArtifact:
        path = self._path(cache_key, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact_data = dump_artifact(value)
        artifact_id = sha256_bytes(artifact_data)
        if path.exists():
            existing = self._decode(path, cache_key)
            if existing.artifact_id != artifact_id:
                raise CacheConflictError(
                    f"Producer generated different artifacts for cache key {cache_key}: "
                    f"{existing.artifact_id} != {artifact_id}")
        envelope = {
            "format": _STORE_FORMAT,
            "cache_key": cache_key,
            "artifact_id": artifact_id,
            "artifact": artifact_data,
            "provenance": provenance,
        }
        raw = pickle.dumps(envelope, protocol=5)
        temporary_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix="pending-", delete=False) as handle:
                temporary_name = handle.name
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        finally:
            if temporary_name is not None and os.path.exists(temporary_name):
                os.unlink(temporary_name)
        self.bytes_written += len(raw)
        return StoredArtifact(value, artifact_id, provenance)

    def entry_count(self) -> int:
        return sum(1 for _ in self.root.rglob("*.cache"))

    def footprint_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.root.rglob("*.cache"))

    def counters(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bytes_read": self.bytes_read,
            "bytes_written": self.bytes_written,
            "footprint_bytes": self.footprint_bytes(),
        }
