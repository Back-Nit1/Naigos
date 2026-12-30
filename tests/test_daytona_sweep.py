"""The Daytona launcher's pure parts. Nothing here touches the network."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "daytona_sweep.py"
_spec = importlib.util.spec_from_file_location("daytona_sweep", _PATH)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


def test_first_batch_covers_every_cell_and_seeds_do_not_overlap():
    jobs = ds.build_jobs(batches=2, seeds=16)
    cells = len(ds.MARGINS) * len(ds.THREATS) * len(ds.RED_LEVELS)
    assert len(jobs) == 2 * cells
    assert {j["batch"] for j in jobs[:cells]} == {0}
    assert {j["base_seed"] for j in jobs} == {ds.FIRST_SEED, ds.FIRST_SEED + 16}


def test_merge_weights_batches_by_sorties():
    def payload(n, survival):
        cell = {"margin": 0.0, "n_threat_active": 4, "red_level": 0.2}
        return {"rollout": {"sorties_per_arm": n},
                "cells": [{"cell": cell, "arms": {"cbf": {"survival_rate": survival}}}]}

    (row,) = ds.merge([payload(10, 1.0), payload(30, 0.0)])
    assert row["sorties"] == 40
    assert row["survival_rate"] == 0.25


def test_full_launch_stays_under_the_default_spend_cap():
    assert ds.usd_per_hour(100, 2, 4) * 23 / 60 < 25.0
