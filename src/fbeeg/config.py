"""Loading of the analysis configuration and local paths, and file checksums.

``config/analysis.yaml`` (tracked) holds every analysis parameter and seed; ``config/paths.yaml`` (untracked, copied
from ``config/paths.example.yaml``) holds local dataset and output locations, resolved against the repository root.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml

_CHUNK_BYTES = 1 << 20


def repository_root() -> Path:
    """Absolute path of the repository root (the directory containing ``config/`` and ``src/``)."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping; an empty file gives an empty dict."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"{path}: top level must be a mapping, found {type(content).__name__}")
    return content


def load_analysis_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Analysis parameters and seeds by section name, from ``path`` or ``config/analysis.yaml``."""
    if path is None:
        path = repository_root() / "config" / "analysis.yaml"
    return load_yaml(path)


def resolve_paths(entries: Any, base: str | os.PathLike) -> Any:
    """Replace every string in a nested mapping or list with an absolute ``Path``.

    ``~`` is expanded and relative paths are resolved against ``base``; non-string values are unchanged.
    """
    if isinstance(entries, dict):
        return {key: resolve_paths(value, base) for key, value in entries.items()}
    if isinstance(entries, list):
        return [resolve_paths(value, base) for value in entries]
    if isinstance(entries, str):
        candidate = Path(entries).expanduser()
        if not candidate.is_absolute():
            candidate = Path(base) / candidate
        return candidate.resolve()
    return entries


def load_paths(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Local dataset and output locations from ``path`` or ``config/paths.yaml``, as absolute paths.

    Strings are converted by :func:`resolve_paths` against the repository root.
    """
    root = repository_root()
    if path is None:
        path = root / "config" / "paths.yaml"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/paths.example.yaml to config/paths.yaml "
            "and set the local dataset and output locations."
        )
    return resolve_paths(load_yaml(path), root)


def sha256_file(path: str | os.PathLike, chunk_bytes: int = _CHUNK_BYTES) -> str:
    """Lower-case hexadecimal SHA-256 digest of a file (FIPS 180-4), read in chunks of ``chunk_bytes``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()
