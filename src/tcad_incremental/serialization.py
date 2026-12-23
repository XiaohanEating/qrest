from __future__ import annotations

import hashlib
import inspect
import pickle
from pathlib import Path
from typing import Any

from .errors import ArtifactRepresentationError

_ARTIFACT_HEADER = b"TCAD_ARTIFACT\x00"


def _canonical(value: Any) -> Any:
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, bytes):
        return ("bytes", value)
    if isinstance(value, Path):
        return ("path", value.as_posix())
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Configuration dictionary keys must be strings")
        return ("dict", tuple((key, _canonical(value[key])) for key in sorted(value)))
    if isinstance(value, list):
        return ("list", tuple(_canonical(item) for item in value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_canonical(item) for item in value))
    module = type(value).__module__
    if module.startswith("numpy"):
        import numpy as np

        if isinstance(value, np.ndarray):
            return ("ndarray", value.dtype.str, value.shape, value.tobytes(order="C"))
        if isinstance(value, np.generic):
            return ("numpy_scalar", value.dtype.str, _canonical(value.item()))
    raise TypeError(f"No canonical configuration encoding for {type(value).__name__}")


def canonical_bytes(value: Any) -> bytes:
    return pickle.dumps(_canonical(value), protocol=5)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_value(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def function_fingerprint(function: callable) -> str:
    identity = f"{getattr(function, '__module__', '')}.{getattr(function, '__qualname__', '')}"
    try:
        body = inspect.getsource(function).encode("utf-8")
    except (OSError, TypeError):
        code = getattr(function, "__code__", None)
        body = repr((getattr(code, "co_code", b""), getattr(code, "co_consts", ()))).encode("utf-8")
    return sha256_bytes(identity.encode("utf-8") + b"\x00" + body)


def dump_artifact(value: Any) -> bytes:
    try:
        if type(value).__module__.split(".")[0] == "stim":
            if type(value).__name__ == "Circuit":
                from .stim_codec import circuit_to_bytes

                return _ARTIFACT_HEADER + b"stim.Circuit.v3\x00" + circuit_to_bytes(value)
            if type(value).__name__ == "DetectorErrorModel":
                from .stim_codec import dem_to_bytes

                return _ARTIFACT_HEADER + b"stim.DetectorErrorModel.v3\x00" + dem_to_bytes(value)
        return _ARTIFACT_HEADER + b"pickle\x00" + pickle.dumps(value, protocol=5)
    except ArtifactRepresentationError:
        raise
    except (AttributeError, TypeError, ValueError, pickle.PickleError) as exc:
        raise ArtifactRepresentationError(
            f"No lossless artifact representation for {type(value).__name__}") from exc


def load_artifact(data: bytes) -> Any:
    if not data.startswith(_ARTIFACT_HEADER):
        raise ValueError("Unknown artifact serialization format")
    kind, payload = data[len(_ARTIFACT_HEADER):].split(b"\x00", 1)
    if kind == b"pickle":
        return pickle.loads(payload)
    if kind == b"stim.Circuit.v3":
        from .stim_codec import circuit_from_bytes

        return circuit_from_bytes(payload)
    if kind == b"stim.DetectorErrorModel.v3":
        from .stim_codec import dem_from_bytes

        return dem_from_bytes(payload)
    if kind in {b"stim.Circuit", b"stim.DetectorErrorModel"}:
        raise ValueError("Legacy display-text Stim artifacts are lossy and cannot be loaded")
    if kind in {b"stim.Circuit.v2", b"stim.DetectorErrorModel.v2"}:
        raise ValueError("Legacy v2 Stim artifacts have incomplete target and repeat metadata")
    raise ValueError(f"Unknown artifact kind: {kind!r}")


def artifact_digest(value: Any) -> str:
    return sha256_bytes(dump_artifact(value))


def artifact_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(artifact_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(artifact_equal(a, b) for a, b in zip(left, right))
    if type(left).__module__.split(".")[0] == "stim" and type(left).__name__ in {"Circuit", "DetectorErrorModel"}:
        return bool(left == right)
    if type(left).__module__.startswith("numpy"):
        import numpy as np

        if isinstance(left, np.ndarray):
            return (left.dtype == right.dtype and left.shape == right.shape
                    and left.tobytes(order="C") == right.tobytes(order="C"))
    return artifact_digest(left) == artifact_digest(right)
