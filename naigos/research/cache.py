"""Idempotent, cited cache for every raw artifact the research agent pulls.

Contract (spec section 8):
  * fetch -> cache -> cite. Nothing enters the env without a cited source.
  * idempotent + offline-after-first-run: a second run re-reads the cache and makes no network
    calls unless ``force=True`` or the artifact is missing.
  * every artifact records its source key, URL, license, sha256 and fetch timestamp in
    ``data_cache/manifest.json``, which is the provenance ledger ``docs/DATA.md`` is rendered from.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .allowlist import ALLOWLIST, check_url, checked_request

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The local default, unchanged: ``data_cache/`` next to the package.
DEFAULT_CACHE_DIR = REPO_ROOT / "data_cache"
# Module globals rather than constants baked into each function, because every
# reader below looks them up at call time -- which is what lets a snapshot
# worker point the same code at a snapshot-specific root (``set_cache_dir``,
# or ``NAIGOS_CACHE_DIR`` before import) without a second code path.
CACHE_DIR = Path(os.environ.get("NAIGOS_CACHE_DIR") or DEFAULT_CACHE_DIR)
MANIFEST_PATH = CACHE_DIR / "manifest.json"


def cache_dir() -> Path:
    """The cache root in effect right now."""
    return CACHE_DIR


def set_cache_dir(path: str | os.PathLike) -> Path:
    """Point the cache (and its manifest) at ``path``. Returns the previous root.

    Prefer ``naigos.research.roots.research_roots``, which restores the previous
    root on exit; this is the primitive it is built on.
    """
    global CACHE_DIR, MANIFEST_PATH
    previous = CACHE_DIR
    CACHE_DIR = Path(path)
    MANIFEST_PATH = CACHE_DIR / "manifest.json"
    return previous

USER_AGENT = "naigos-research/0.1 (open-data research agent; contact via repository)"


def _safe_cache_path(rel_path: str) -> Path:
    """Resolve ``rel_path`` under ``CACHE_DIR`` and reject traversal or absolute paths."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise ValueError(f"unsafe cache path {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or p.drive:
        raise ValueError(f"unsafe absolute cache path {rel_path!r}")
    dest = CACHE_DIR / p
    if not dest.resolve().is_relative_to(CACHE_DIR.resolve()):
        raise ValueError(f"unsafe cache path {rel_path!r}: escapes {CACHE_DIR}")
    return dest


@dataclass
class Artifact:
    """One cached raw file plus the provenance needed to cite it."""

    key: str
    source_key: str
    url: str
    path: str
    bytes: int
    sha256: str
    fetched_at: str
    license: str
    citation: str
    note: str = ""

    @property
    def abs_path(self) -> Path:
        return _safe_cache_path(self.path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_manifest() -> dict[str, dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text())


def save_manifest(manifest: dict[str, dict[str, Any]]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def get_artifact(key: str) -> Artifact | None:
    """Return the cached artifact for ``key`` if it exists on disk and passes SHA-256 verification."""
    entry = load_manifest().get(key)
    if entry is None:
        return None
    art = Artifact(**entry)
    path = art.abs_path
    if not path.exists():
        return None
    actual_sha = sha256_bytes(path.read_bytes())
    if actual_sha != art.sha256:
        raise ValueError(
            f"cached artifact {key!r} at {path} failed sha256 verification: "
            f"expected {art.sha256}, got {actual_sha}"
        )
    return art


def record(
    key: str,
    source_key: str,
    url: str,
    rel_path: str,
    payload: bytes,
    note: str = "",
) -> Artifact:
    """Write ``payload`` to the cache and register it in the manifest."""
    src = ALLOWLIST[source_key]
    dest = _safe_cache_path(rel_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    art = Artifact(
        key=key,
        source_key=source_key,
        url=url,
        path=rel_path,
        bytes=len(payload),
        sha256=sha256_bytes(payload),
        fetched_at=_now(),
        license=src.license,
        citation=src.citation,
        note=note,
    )
    manifest = load_manifest()
    manifest[key] = asdict(art)
    save_manifest(manifest)
    return art


def fetch(
    key: str,
    source_key: str,
    url: str,
    rel_path: str,
    *,
    force: bool = False,
    note: str = "",
    params: dict[str, Any] | None = None,
    timeout: int = 120,
    validate: Callable[[bytes], bool] | None = None,
) -> Artifact:
    """Fetch ``url`` (allowlist-checked) into the cache, or return the cached artifact.

    ``validate`` guards against an upstream that answers HTTP 200 with an error
    text instead of data (Open-Meteo does, on a server-side timeout): a body it
    rejects is never cached, and a cached body it rejects is fetched again
    rather than trusted forever.
    """
    cached = get_artifact(key)
    if cached is not None and not force:
        if validate is None or validate(cached.abs_path.read_bytes()):
            return cached
    check_url(url, source_key)
    resp = checked_request(
        "GET", url, source_key, params=params, timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    if validate is not None and not validate(resp.content):
        raise RuntimeError(
            f"{source_key}: {resp.url} answered {resp.status_code} with a body that is not the "
            f"expected data ({resp.content[:120]!r}); not caching it -- rerun to retry")
    return record(key, source_key, resp.url, rel_path, resp.content, note=note)


def produce(
    key: str,
    source_key: str,
    url: str,
    rel_path: str,
    builder: Callable[[], bytes],
    *,
    force: bool = False,
    note: str = "",
) -> Artifact:
    """Cache an artifact produced by ``builder`` (used where a library, not HTTP, does the pull)."""
    cached = get_artifact(key)
    if cached is not None and not force:
        return cached
    return record(key, source_key, url, rel_path, builder(), note=note)
