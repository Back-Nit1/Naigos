"""Regression tests for `--checkpoint auto`/`latest` and UTF-8 IO in replay.py."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import jax
import orbax.checkpoint as ocp
import pytest

from naigos.demo import replay
from naigos.env.config import EnvConfig
from naigos.env.flight_env import NaigosEnv
from naigos.rl import checkpoint as ckpt_mod
from naigos.rl import policies
from naigos.rl.checkpoint import CheckpointError, resolve_dynamic_checkpoint


@pytest.mark.parametrize("spec", ["auto", "latest"])
def test_resolve_checkpoint_path_auto_and_latest_match_dynamic_resolver(spec):
    expected = resolve_dynamic_checkpoint(spec)
    got = replay._resolve_checkpoint_path(spec)
    assert got == expected
    assert got.exists() and got.is_dir()


def test_resolve_checkpoint_path_preserves_explicit_paths(tmp_path):
    explicit = Path("checkpoints/theatre_1000")
    assert replay._resolve_checkpoint_path(str(explicit)) == explicit

    missing = tmp_path / "not_a_checkpoint"
    assert replay._resolve_checkpoint_path(str(missing)) == missing


@pytest.mark.parametrize("spec", ["auto", "latest", "checkpoints/theatre_1000"])
def test_replay_main_resolves_and_loads_shipped_checkpoint(spec, tmp_path, monkeypatch):
    """Verify replay.main resolves auto/latest/explicit, loads the real Orbax
    checkpoint, passes the resolved path to provenance, and writes UTF-8 JSON."""
    seen_provenance: list[dict] = []

    def fake_run(env, trained_params, n_worlds, seed, **kwargs):
        assert isinstance(trained_params, dict) and trained_params
        dummy = {
            "summary": {
                "survival_rate": 1.0,
                "objective_rate": 1.0,
                "shootdowns": 0,
                "terrain_losses": 0,
                "bounds_losses": 0,
                "mean_detection_prob": 0.1,
                "mean_track_quality": 0.0,
                "mean_min_agl_m": 250.0,
                "cbf_infeasible_rate": 0.0,
            }
        }
        return {
            "untrained": dummy,
            "trained": dummy,
            "direct_route_baseline": dummy,
            "avoid_nap_baseline": dummy,
        }

    def fake_to_json(results, cfg, path, **kwargs):
        seen_provenance.append(kwargs.get("provenance") or {})
        path.write_text(json.dumps({"provenance": kwargs.get("provenance")}), encoding="utf-8")
        return path

    monkeypatch.setattr(replay, "run", fake_run)
    monkeypatch.setattr(replay, "to_json", fake_to_json)
    monkeypatch.setattr(replay, "plot", lambda *a, **k: None)

    out_dir = tmp_path / f"out_{spec.replace('/', '_')}"
    rc = replay.main([
        "--checkpoint", spec,
        "--synthetic",
        "--worlds", "1",
        "--seed", "7",
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "summary.json").is_file()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) >= {"untrained", "trained", "direct_route_baseline", "avoid_nap_baseline"}

    # Provenance must carry the resolved checkpoint (e.g. theatre_1000), never literal "auto"/"latest".
    assert len(seen_provenance) == 1
    ckpt_meta = seen_provenance[0].get("checkpoint")
    if isinstance(ckpt_meta, dict):
        assert ckpt_meta.get("name") not in ("auto", "latest")
    elif isinstance(ckpt_meta, str):
        assert ckpt_meta not in ("auto", "latest")


def test_replay_main_end_to_end_synthetic_with_auto_checkpoint(tmp_path, monkeypatch):
    """End-to-end replay.main('--checkpoint auto') against a real synthetic Orbax checkpoint."""
    cfg = EnvConfig()
    env = NaigosEnv(cfg)
    actor = policies.create_actor(cfg)
    _, obs = env.reset(jax.random.PRNGKey(0))
    params = actor.init(
        jax.random.PRNGKey(1),
        obs.ego, obs.threats, obs.threat_mask, obs.friends, obs.friend_mask,
    )

    ckpt_dir = tmp_path / "checkpoints" / "ckpt_000001"
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    ocp.PyTreeCheckpointer().save(ckpt_dir.resolve(), {"actor": params, "red_level": 0.0})
    ckpt_mod.publish_dynamic_checkpoint(ckpt_dir, dest_root=tmp_path / "checkpoints")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(replay, "plot", lambda *a, **k: None)

    out_dir = tmp_path / "out_e2e"
    rc = replay.main([
        "--checkpoint", "auto",
        "--synthetic",
        "--worlds", "1",
        "--seed", "3",
        "--out", str(out_dir),
    ])
    assert rc == 0
    demo = json.loads((out_dir / "demo.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "trained" in demo["worlds"]
    assert "trained" in summary


def test_replay_main_invalid_explicit_path_raises_checkpoint_error(tmp_path):
    bad = tmp_path / "does_not_exist"
    with pytest.raises(CheckpointError):
        replay.main([
            "--checkpoint", str(bad),
            "--synthetic",
            "--worlds", "1",
            "--out", str(tmp_path / "out"),
        ])


def test_replay_main_auto_without_checkpoints_raises_file_not_found(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        replay.main([
            "--checkpoint", "auto",
            "--synthetic",
            "--worlds", "1",
            "--out", str(tmp_path / "out"),
        ])


def test_every_text_io_call_in_replay_py_specifies_utf8():
    """Guard against read_text()/write_text()/open() in replay.py omitting encoding='utf-8'."""
    replay_path = Path(replay.__file__)
    tree = ast.parse(replay_path.read_text(encoding="utf-8"))
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text"):
                enc_kw = [kw for kw in node.keywords if kw.arg == "encoding"]
                if not enc_kw or not (
                    isinstance(enc_kw[0].value, ast.Constant)
                    and str(enc_kw[0].value.value).lower() == "utf-8"
                ):
                    missing.append((node.lineno, node.func.attr))
            elif isinstance(node.func, ast.Name) and node.func.id == "open":
                enc_kw = [kw for kw in node.keywords if kw.arg == "encoding"]
                if not enc_kw:
                    missing.append((node.lineno, "open"))
    assert missing == [], f"text IO without encoding='utf-8' in replay.py: {missing}"
