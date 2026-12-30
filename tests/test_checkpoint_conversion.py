"""Offline regression checks for the trusted legacy checkpoint migration."""

import pickle

import pytest

from naigos.rl import checkpoint
from scripts import convert_checkpoint


def test_converter_requires_explicit_trust_before_loading(tmp_path, monkeypatch):
    src = tmp_path / "old.pkl"
    src.write_bytes(b"invalid")
    monkeypatch.setattr(pickle, "load", lambda f: pytest.fail("unexpected deserialization"))
    with pytest.raises(SystemExit, match="2"):
        convert_checkpoint.main([str(src), str(tmp_path / "output")])


def test_conversion_preserves_previous_checkpoint_and_unrelated_files(tmp_path, monkeypatch):
    src = tmp_path / "old.pkl"
    dst = tmp_path / "output"
    unrelated = tmp_path / "output.tmp"
    unrelated.mkdir()
    src.write_bytes(pickle.dumps({"schema": 3, "actor": {"weight": 1}}))

    def save(path, tree):
        path.mkdir()
        (path / "_METADATA").write_text(str(tree["schema"]))

    monkeypatch.setattr(checkpoint, "save_pytree", save)
    monkeypatch.setattr(checkpoint, "load", lambda path: (path / "_METADATA").read_text())
    convert_checkpoint.convert(src, dst)
    assert checkpoint.load(dst) == "4"
    assert unrelated.is_dir()

    def fail_save(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(checkpoint, "save_pytree", fail_save)
    with pytest.raises(OSError, match="write failed"):
        convert_checkpoint.convert(src, dst, force=True)
    assert checkpoint.load(dst) == "4"
    with pytest.raises(SystemExit, match="non-checkpoint"):
        convert_checkpoint.convert(src, unrelated, force=True)
    assert unrelated.is_dir()
