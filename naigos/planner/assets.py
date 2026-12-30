"""Pinned, hash-verified local assets for the offline Qwen planner."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

SPEC_PATH = Path(__file__).with_name("qwen3_0_6b_base.json")
DEFAULT_MODEL_DIR = Path("models/qwen3-0.6b-base")
FETCH_TIMEOUT_S = 120
SAFE_ASSET_EXTENSIONS = frozenset({".safetensors", ".json", ".txt", ".model", ".tiktoken", ".md"})
SAFE_ASSET_FILENAMES = frozenset({"LICENSE"})


class ModelAssetError(RuntimeError):
    pass


def _validate_asset_name(root_resolved: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ModelAssetError(f"unsafe model asset filename {name!r}")
    rel = Path(name)
    if rel.is_absolute() or rel.name != name:
        raise ModelAssetError(f"unsafe model asset filename {name!r}")
    suffix = rel.suffix.lower()
    if suffix not in SAFE_ASSET_EXTENSIONS and name not in SAFE_ASSET_FILENAMES:
        raise ModelAssetError(
            f"disallowed model asset extension for {name!r}; allowed extensions: "
            f"{sorted(SAFE_ASSET_EXTENSIONS)} or filenames {sorted(SAFE_ASSET_FILENAMES)}"
        )
    candidate = root_resolved / name
    if not candidate.resolve().is_relative_to(root_resolved):
        raise ModelAssetError(f"model asset {name!r} escapes {root_resolved}")
    return candidate


def load_spec() -> dict:
    spec = json.loads(SPEC_PATH.read_text())
    if spec.get("schema") != "naigos.planner-model-assets/1":
        raise ModelAssetError(f"unsupported planner model asset spec in {SPEC_PATH}")
    return spec


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(block_size):
            h.update(block)
    return h.hexdigest()


def verify_model_dir(model_dir: str | os.PathLike = DEFAULT_MODEL_DIR) -> dict:
    root = Path(model_dir)
    if not root.is_dir():
        raise ModelAssetError(f"invalid local Qwen assets:\n  - model directory missing: {root}")
    root_resolved = root.resolve()
    spec = load_spec()
    problems: list[str] = []
    expected_names: set[str] = set()
    for row in spec["files"]:
        name = row["name"]
        try:
            path = _validate_asset_name(root_resolved, name)
        except ModelAssetError as exc:
            problems.append(str(exc))
            continue
        if name in expected_names:
            problems.append(f"duplicate asset entry {name!r}")
            continue
        expected_names.add(name)
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        size = path.stat().st_size
        if size != row["bytes"]:
            problems.append(f"{name}: {size} bytes, expected {row['bytes']}")
            continue
        got = sha256_file(path)
        if got != row["sha256"]:
            problems.append(f"{name}: sha256 {got}, expected {row['sha256']}")
    actual_entries = sorted(p.name for p in root_resolved.iterdir())
    unexpected = [n for n in actual_entries if n not in expected_names]
    if unexpected:
        problems.append(f"unexpected extra files in {root}: {unexpected}")
    if problems:
        raise ModelAssetError("invalid local Qwen assets:\n  - " + "\n  - ".join(problems))
    return {
        "model_dir": str(root), "repo_id": spec["repo_id"], "revision": spec["revision"],
        "files": len(spec["files"]), "bytes": sum(row["bytes"] for row in spec["files"]),
    }


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not isinstance(newurl, str) or not newurl.lower().startswith("https://"):
            raise ModelAssetError(f"refusing non-HTTPS redirect during model fetch: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_model(model_dir: str | os.PathLike = DEFAULT_MODEL_DIR) -> dict:
    """Explicitly download the immutable revision, then verify every byte."""

    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    spec = load_spec()
    base = f"https://huggingface.co/{spec['repo_id']}/resolve/{spec['revision']}"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    for row in spec["files"]:
        target = _validate_asset_name(root_resolved, row["name"])
        if target.exists() and target.stat().st_size == row["bytes"] and sha256_file(target) == row["sha256"]:
            continue
        fd, tmp = tempfile.mkstemp(dir=root_resolved, prefix=f".{row['name']}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as out, opener.open(
                f"{base}/{row['name']}", timeout=FETCH_TIMEOUT_S
            ) as response:
                while block := response.read(1024 * 1024):
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            staged = Path(tmp)
            if staged.stat().st_size != row["bytes"] or sha256_file(staged) != row["sha256"]:
                raise ModelAssetError(f"downloaded {row['name']} failed its pinned size/hash")
            os.replace(staged, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
    return verify_model_dir(root)
