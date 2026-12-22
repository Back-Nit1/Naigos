"""Modal Volumes refuse hard links; the trace writer must still never overwrite."""

import os

import pytest

from naigos.trajectory import io


def test_publishes_without_hard_links(tmp_path, monkeypatch):
    def refuse(*_):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    target = tmp_path / "metadata.json"
    io._write_once_bytes(target, b"first")
    with pytest.raises(io.ImmutableDatasetError):
        io._write_once_bytes(target, b"second")
    assert target.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["metadata.json"]
