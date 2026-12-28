"""Search planner: unit checks, and a benchmark against simpler searches.

The truth (group positions) exists only in this file's `simulate`, which hands the
planner nothing but detections. Full table: `python tests/test_rescue_search.py [seeds]`.
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from naigos.mission import search
from naigos.mission.search import SearchPlanner, detection_probability, look, path_length

B = (0.0, 20_000.0, 0.0, 20_000.0)
DT, V, BANK = 2.0, 120.0, math.radians(45)  # 1468 m turn radius
HALF = math.tan(math.radians(35))


# ------------------------------------------------------------------ harness
def lanes(box, swath, n):
    """Per plane, the two-way lanes of its own horizontal strip."""
    x0, x1, y0, y1 = box
    out, h = [], (y1 - y0) / n
    k = max(1, math.ceil(h / (0.9 * swath)))
    for i in range(n):
        ys = y0 + i * h + (np.arange(k) + 0.5) * h / k
        out.append([(x0, x1, y) if j % 2 == 0 else (x1, x0, y) for j, y in enumerate(ys)])
    return out


def simulate(mode, seed, *, size=30_000.0, alt=900.0, deadline=1800.0, lkp=None, lkp_wrong=False,
             pd_scale=1.0, threats=0, n=4, n_groups=3):
    """Point-mass planes. Returns (first find s, last find s, fraction found, s inside a threat)."""
    rng = np.random.default_rng(seed)  # the same world for every mode
    box = (0.0, size, 0.0, size)
    centre = rng.uniform(0.3 * size, 0.7 * size, 2)
    risk = np.column_stack([rng.uniform(0.2, 0.8, (threats, 2)) * size, np.full(threats, 4000.0)])
    groups = []
    while len(groups) < n_groups:
        g = (rng.uniform(0, size, 2) if lkp is None or lkp_wrong else rng.normal(centre, lkp / 2))
        clear = all(np.hypot(*(g - r[:2])) > r[2] + 700 for r in risk)
        if clear and (0 <= g).all() and (g <= size).all():
            groups.append(g)
    groups = np.array(groups)
    visible = rng.random(n_groups) >= search.P_UNDETECTABLE
    noise = np.random.default_rng(seed + 10_000)

    pos = np.column_stack([np.zeros(n), (np.arange(n) + 0.5) * size / n])
    psi, phi, alive = np.zeros(n), np.zeros(n), np.ones(n, bool)
    found = np.full(n_groups, np.inf)
    draw = noise.random((n, n_groups))  # one draw per pass: frames of a pass are one look
    last = np.full((n, n_groups), -(10**6))
    suspects, exposed = [], 0.0
    planner = SearchPlanner(box, n, 500.0, prior=None if lkp is None else (*centre, lkp), seed=seed)
    swath = 2 * alt * HALF
    if mode == "lawnmower":
        plan = lanes(box, swath, n)
        if lkp is not None:  # a planned search starts with the box the report gives
            near = (max(0, centre[0] - lkp), min(size, centre[0] + lkp),
                    max(0, centre[1] - lkp), min(size, centre[1] + lkp))
            plan = [a + b for a, b in zip(lanes(near, swath, n), plan)]
        leg, started = [0] * n, [False] * n
    way = rng.uniform(0, size, (n, 2))

    for step in range(int(deadline / DT)):
        if mode == "belief":
            tgt = planner.targets(pos, psi, alive, risk if threats else None)
        elif mode == "random":
            for i in range(n):
                if np.hypot(*(way[i] - pos[i])) < 1000:
                    way[i] = noise.uniform(0, size, 2)
            tgt = way
        elif mode == "oracle":
            left = [g for g in range(n_groups) if not np.isfinite(found[g]) and visible[g]]
            tgt = np.array([groups[min(left, key=lambda g: np.hypot(*(groups[g] - p)))] if left
                            else p + 1 for p in pos])
        else:
            tgt = np.empty((n, 2))
            for i in range(n):
                xa, xb, y = plan[i][leg[i] % len(plan[i])]
                d = 1.0 if xb > xa else -1.0
                if not started[i]:
                    started[i] = np.hypot(pos[i, 0] - xa, pos[i, 1] - y) < 800 or (
                        abs(pos[i, 1] - y) < 800 and abs(pos[i, 0] - xa) < 2000)
                if started[i] and (pos[i, 0] - xb) * d > -alt * HALF:
                    leg[i], started[i] = leg[i] + 1, False
                    xa, xb, y = plan[i][leg[i] % len(plan[i])]
                    d = 1.0 if xb > xa else -1.0
                    started[i] = abs(xa - pos[i, 0]) < 2000
                tgt[i] = (pos[i, 0] + 1500 * d, y) if started[i] else (xa, y)
        err = np.arctan2(tgt[:, 1] - pos[:, 1], tgt[:, 0] - pos[:, 0]) - psi
        err = np.arctan2(np.sin(err), np.cos(err))
        phi = phi + 0.8 * (np.clip(err / 0.5, -1, 1) * BANK - phi)
        psi = psi + DT * 9.81 * np.tan(phi) / V
        pos = pos + DT * V * np.column_stack([np.cos(psi), np.sin(psi)])
        t = (step + 1) * DT
        exposed += DT * sum(bool((np.hypot(risk[:, 0] - p[0], risk[:, 1] - p[1]) < risk[:, 2]).any())
                            for p in pos)

        dets = [None] * n
        for i in range(n):
            pd = pd_scale * look(*(groups - pos[i]).T, psi[i], phi[i], alt) * visible
            in_view = pd > 0
            fresh = in_view & (step - last[i] > search.LOOK_GAP_STEPS)
            draw[i, fresh] = noise.random(int(fresh.sum()))
            last[i, in_view] = step
            hits = np.flatnonzero((draw[i] < pd) & ~np.isfinite(found))
            if hits.size:
                found[hits[0]] = t
                dets[i] = (*(groups[hits[0]] + noise.normal(0, 60, 2)), 0.8)
            elif noise.random() < search.P_FALSE:
                dets[i] = (*(pos[i] + noise.uniform(-0.5, 0.5, 2) * swath), 0.4)
                suspects.append(dets[i])
        if np.isfinite(found).all():
            break
        if mode == "belief":
            planner.observe(pos, psi, phi, np.full(n, alt), alive, dets)
            for g in np.flatnonzero(found == t):
                planner.mark_resolved(*groups[g], 400.0)  # recovery itself is not modelled
            for s in [s for s in suspects if (np.hypot(*(pos - s[:2]).T) < 600).any()
                      and s not in dets]:
                planner.mark_resolved(s[0], s[1], 100.0)  # flown over and rejected
                suspects.remove(s)
    ok = np.isfinite(found)
    return (found.min(), found.max(), ok.mean(), exposed)


SCENARIOS = {
    "uniform 30 km, 900 m": {},
    "uniform 30 km, 2000 m": dict(alt=2000.0),
    "same, true Pd halved": dict(pd_scale=0.5),
    "good report 60 km, r 10 km": dict(size=60_000.0, lkp=10_000.0),
    "wrong report 60 km, r 10 km": dict(size=60_000.0, lkp=10_000.0, lkp_wrong=True, deadline=3600.0),
    "uniform 30 km, 3 threats": dict(threats=3),
}


def _job(a):
    return simulate(a[0], a[1], **a[2])


def benchmark(seeds):
    from multiprocessing import Pool

    print("| scenario | search | first find median s | p90 s | found any | groups found | all found | threat s "
          "| first find minus belief, mean s (se) |")
    print("|---|---|---|---|---|---|---|---|---|")
    with Pool() as pool:
        for name, kw in SCENARIOS.items():
            for mode in ("belief", "lawnmower", "random", "oracle"):
                r = np.array(pool.map(_job, [(mode, s, kw) for s in range(seeds)], chunksize=4))
                # Paired by seed; a search that found nothing counts as the deadline.
                t = np.minimum(r[:, 0], kw.get("deadline", 1800.0))
                base = t if mode == "belief" else base
                diff, se = (t - base).mean(), (t - base).std() / math.sqrt(seeds)
                q = [np.percentile(r[:, 0], p, method="higher") for p in (50, 90)]
                q = ["%.0f" % v if np.isfinite(v) else "not found" for v in q]
                print(f"| {name} | {mode} | {q[0]} | {q[1]} | {np.isfinite(r[:, 0]).mean():.2f} "
                      f"| {r[:, 2].mean():.2f} | {np.isfinite(r[:, 1]).mean():.2f} "
                      f"| {r[:, 3].mean():.0f} | {diff:+.0f} ({se:.0f}) |", flush=True)


# -------------------------------------------------------------------- tests
def one(p, x, y, det=None, psi=0.0, phi=0.0, alt=900.0, times=1):
    for _ in range(times):
        p.observe([(x, y, alt)], [psi], [phi], [alt], [True], [det])
    return p


def cell(p, x, y):
    return int((y - p.y0) // p.dy), int((x - p.x0) // p.dx)


def far(p, times=30):
    """Fly elsewhere long enough for a new look to be independent."""
    return one(p, 18_000, 18_000, times=times)


def test_module_is_numpy_only():
    tree = ast.parse(Path(search.__file__).read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names == {"__future__", "math", "numpy"}
    code = ("import sys, naigos.mission.search; "
            "assert not {'cv2','mediapipe','jax','naigos.vision'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_footprint_matches_the_camera():
    from naigos.vision.camera import DownwardCamera

    for psi in (0.0, 2.1):
        for phi in (0.0, 0.4, -0.7):
            cam, rng = DownwardCamera(), np.random.default_rng(3)
            n_in = 0
            for _ in range(300):
                dx, dy = rng.uniform(-2500, 2500, 2)
                inside = cam.project_point((5000 + dx, 5000 + dy, 0), (5000, 5000, 900), psi, phi, 900)[2]
                n_in += inside
                assert (look(np.array(dx), np.array(dy), psi, phi, 900.0) > 0) == inside, (psi, phi, dx, dy)
            assert 10 < n_in < 290, (psi, phi)


def test_pd_falls_with_altitude_bank_and_angle():
    def f(x=0.0, h=900.0, phi=0.0):
        return float(detection_probability(x, 0.0, h, h, phi))
    assert f() > f(h=3000) > f(h=5000) > 0
    assert f() == f(phi=0.1) > f(phi=0.3) > f(phi=0.6) > 0
    assert f() > f(x=0.5) > f(x=1.0) > 0 == f(x=1.1) == f(h=6100)


def test_belief_is_a_distribution_whatever_happens():
    rng, p = np.random.default_rng(0), SearchPlanner(B, 4, 400.0, prior=(8e3, 9e3, 3e3))
    for k in range(80):
        pos = rng.uniform(-2000, 22_000, (4, 3))
        pos[0, 0] = np.nan if k == 5 else pos[0, 0]
        alt = rng.uniform(0, 7000, 4)
        dets = [None, (*pos[1, :2], rng.random()), (np.nan, 0, 1), (1e9, 1e9, 1)]
        p.observe(pos, rng.uniform(-4, 4, 4), rng.uniform(-1.5, 1.5, 4), alt, [1, 1, 1, k % 2], dets)
        assert p.belief.min() >= 0 and p.belief.sum() == pytest.approx(1)
        assert 0 <= p.coverage <= 1
        t = p.targets(pos, np.zeros(4), [1, 1, 1, k % 2], [(5e3, 5e3, 3e3)])
        assert t.shape == (4, 2) and np.isfinite(t).all()
    p.mark_resolved(10_000, 10_000, 50_000)
    assert p.belief.sum() == pytest.approx(1)


def test_prior_report_and_array():
    p = SearchPlanner(B, 1, prior=(5000, 15_000, 2000))
    i, j = np.unravel_index(p.belief.argmax(), p.belief.shape)
    assert abs(p.xc[j] - 5000) < 500 and abs(p.yc[i] - 15_000) < 500
    assert p.belief.min() > 0  # a wrong report is not fatal
    d = np.sqrt(p._dist2(5000, 15_000))
    assert 0.78 < p.belief[d < 2000].sum() < 0.92
    a = np.zeros((40, 40))
    a[3, 7] = 2
    assert SearchPlanner(B, 1, prior=a).belief[3, 7] == 1
    for bad in (np.zeros((40, 40)), np.ones((3, 4)), (0, 0, 0), -np.ones((40, 40))):
        with pytest.raises(ValueError):
            SearchPlanner(B, 1, prior=bad)


def test_one_miss_is_bayes():
    p = SearchPlanner(B, 1, 100.0)
    before = p.belief.copy()
    one(p, 10_050, 10_050)
    i, j = cell(p, 10_050, 10_050)
    far_i, far_j = cell(p, 1000, 1000)
    pd = float(detection_probability(0.0, 0.0, 900, 900, 0.0))
    want = (1 - search.P_UNDETECTABLE) * (1 - pd) + search.P_UNDETECTABLE
    got = (p.belief[i, j] / p.belief[far_i, far_j]) / (before[i, j] / before[far_i, far_j])
    assert got == pytest.approx(want, rel=0.02)
    assert p.coverage > 0


def test_consecutive_frames_are_one_look_and_mass_never_reaches_zero():
    a, b = SearchPlanner(B, 1), SearchPlanner(B, 1)
    one(a, 5000, 5000)
    one(b, 5000, 5000, times=200)
    assert np.allclose(a.belief, b.belief)
    one(far(b), 5000, 5000)  # a separate pass is new evidence
    c = cell(a, 5000, 5000)
    assert b.belief[c] < 0.6 * a.belief[c]
    for _ in range(20):
        one(far(b, 20), 5000, 5000)
    assert b.belief[c] > 0.02 * b.belief[cell(b, 1000, 18_000)]


def test_detection_concentrates_at_the_estimate():
    p = one(SearchPlanner(B, 1), 10_000, 10_000, det=(10_300, 9_800, 0.9))
    d = np.sqrt(p._dist2(10_300, 9_800))
    assert p.belief[d < 900].sum() > 0.8
    weak = one(SearchPlanner(B, 1), 10_000, 10_000, det=(10_300, 9_800, 0.05))
    assert weak.belief.max() < p.belief.max()
    many = one(SearchPlanner(B, 1), 10_000, 10_000, det=(10_300, 9_800, 0.9), times=50)
    assert np.allclose(many.belief, p.belief)  # frames of one sighting are not 50 sightings


def test_a_frame_with_a_sighting_does_not_clear_the_rest_of_the_frame():
    p = one(SearchPlanner(B, 1, 100.0), 10_000, 10_000, alt=3000, det=(11_000, 10_000, 0.9))
    other, outside = cell(p, 8800, 10_000), cell(p, 1000, 1000)
    assert p.belief[other] == pytest.approx(p.belief[outside])


def test_a_false_marker_cannot_capture_the_map():
    p = SearchPlanner(B, 1)
    for _ in range(40):  # even when it was "seen" on many separate passes
        one(far(p, 20), 10_000, 10_000, det=(10_250, 10_250, 1.0))
    near = np.sqrt(p._dist2(10_250, 10_250)) < 1000
    assert p.belief[near].sum() > 0.5
    for _ in range(8):
        one(far(p, 20), 10_000, 10_000)
    assert p.belief[near].sum() < 0.05


def test_resolving_one_group_leaves_the_others():
    p = one(SearchPlanner(B, 1), 5000, 5000, det=(5000, 5000, 0.9))
    one(far(p), 15_000, 5000, det=(15_000, 5000, 0.9))
    p.mark_resolved(5000, 5000, 400)
    d1, d2 = np.sqrt(p._dist2(5000, 5000)), np.sqrt(p._dist2(15_000, 5000))
    assert (d1 < 400).any() and p.belief[d1 < 400].sum() == 0
    assert p.belief[d1 < 1200].sum() < 0.05  # halo gone too
    assert p.belief[d2 < 1200].sum() > 0.5
    t = p.targets([(10_000, 5000, 900)], [0.0], [True])[0]
    assert math.hypot(t[0] - 15_000, t[1] - 5000) < 1000
    p.mark_resolved(15_000, 5000, 300)
    t = p.targets([(10_000, 5000, 900)], [0.0], [True])[0]
    assert math.hypot(t[0] - 15_000, t[1] - 5000) > 300  # and the search goes on


def test_path_length():
    R = 1500.0
    f = lambda x, y, psi=0.0: float(path_length(np.array(x), np.array(y), psi, R))  # noqa: E731
    assert f(4000.0, 0.0) == pytest.approx(4000, abs=1)
    assert f(0.0, 4000.0, math.pi / 2) == pytest.approx(4000, abs=1)
    assert f(0.0, 2 * R) == pytest.approx(math.pi * R, rel=0.01)  # half a circle to the left
    assert f(3000.0, 2000.0) == pytest.approx(f(3000.0, -2000.0))
    assert math.isinf(f(0.0, R))  # middle of the turning circle
    assert f(-4000.0, 0.0) > 4000 + math.pi * R * 0.9


def test_targets_are_flyable_and_spread_out():
    p = SearchPlanner(B, 4)
    pos = np.full((4, 3), 10_000.0)
    t = p.targets(pos, np.zeros(4), np.ones(4, bool))
    sep = np.hypot(*(t[:, None] - t[None]).transpose(2, 0, 1))
    assert sep[~np.eye(4, dtype=bool)].min() > 1500
    assert np.isfinite(path_length(*(t - 10_000).T, 0.0, p.R)).all()
    assert (np.hypot(*(t - 10_000).T) > 600).all()


def test_sighting_underneath_or_beside_is_not_chased():
    for where in ((10_050, 10_050), (10_100, 11_400)):
        p = one(SearchPlanner(B, 1), 10_000, 10_000, det=(*where, 0.9))
        t = p.targets([(10_000, 10_000, 900)], [0.0], [True])[0]
        assert np.isfinite(path_length(*(t - 10_000), 0.0, p.R))
        assert math.hypot(*(t - 10_000)) > 600


def test_gain_is_weighed_against_distance():
    a = np.full((40, 40), 1e-6)
    a[20, 10], a[20, 38] = 1.0, 1.2
    t = SearchPlanner(B, 1, prior=a).targets([(1000, 10_250, 900)], [0.0], [True])[0]
    assert math.hypot(t[0] - 5250, t[1] - 10_250) < 800
    a[20, 10] = 0.01
    t = SearchPlanner(B, 1, prior=a).targets([(1000, 10_250, 900)], [0.0], [True])[0]
    assert math.hypot(t[0] - 19_250, t[1] - 10_250) < 800


def test_known_threats_are_avoided():
    a = np.full((40, 40), 1e-4)
    a[20, 20] = 1.0  # the best cell is inside the threat
    for as_grid in (False, True):
        p = SearchPlanner(B, 4, prior=a)
        r = [(10_250, 10_250, 3000)]
        risk = p._risk_grid(r) if as_grid else r
        pos, psi = np.array([(500, 3000 + 4000 * i, 900) for i in range(4)]), np.zeros(4)
        assert (np.hypot(*(p.targets(pos, psi, [1] * 4) - 10_250).T).min()) < 1000, as_grid
        q = SearchPlanner(B, 4, prior=a)
        assert (np.hypot(*(q.targets(pos, psi, [1] * 4, risk) - 10_250).T) > 3000).all(), as_grid


def test_dead_planes_hold_and_release_their_goal():
    a = np.full((40, 40), 1e-6)
    a[20, 30] = 1.0
    p = SearchPlanner(B, 2, prior=a)
    pos = np.array([(1000.0, 10_250.0, 900), (1000.0, 2000.0, 900)])
    p.targets(pos, [0.0, 0.0], [True, True])
    t = p.targets(pos, [0.0, 0.0], [False, True])
    assert (t[0] == pos[0, :2]).all()
    assert math.hypot(t[1, 0] - 15_250, t[1, 1] - 10_250) < 800


def test_same_seed_same_answer():
    a = np.full((41, 40), 1e-6)
    a[10, 20] = a[30, 20] = 1.0  # two equal places, mirrored about the plane's path

    def run(seed):
        p = SearchPlanner((0, 20_000, 0, 20_500), 1, prior=a, seed=seed)
        return p.targets([(2250.0, 10_250.0)], [0.0], [True])
    assert (run(1) == run(1)).all()
    assert len({run(s).tobytes() for s in range(8)}) > 1


def test_targets_depend_on_observations_only(monkeypatch):
    """Different hidden truth, same observations: identical targets, frame by frame.

    The truth also sits in every place code could reach for it in this process.
    """
    import naigos.mission

    def run(truth):
        naigos.mission.groups = search.groups = truth
        p = SearchPlanner(B, 4, seed=3)
        assert set(p.__init__.__code__.co_varnames[:7]) == {
            "self", "bounds", "n_planes", "cell_m", "prior", "seed", "turn_radius_m"}
        pos, psi, out = np.array([(0.0, 2500 + 5000 * i) for i in range(4)]), np.zeros(4), []
        for k in range(150):
            dets = [None, (9000.0, 9000.0, 0.7) if k == 60 else None, None, None]
            p.observe(pos, psi, np.zeros(4), np.full(4, 900.0), np.ones(4), dets)
            t = p.targets(pos, psi, np.ones(4))
            if k == 100:
                p.mark_resolved(9000, 9000, 400)
            out.append(t)
            want = np.arctan2(*(t - pos).T[::-1])
            psi = psi + np.clip(np.arctan2(np.sin(want - psi), np.cos(want - psi)), -0.16, 0.16)
            pos = pos + 240 * np.column_stack([np.cos(psi), np.sin(psi)])
        return np.array(out)

    try:
        a, b = run([(3000.0, 4000.0)]), run([(17_000.0, 16_000.0), (500.0, 19_000.0)])
    finally:
        del naigos.mission.groups, search.groups
    assert (a == b).all()

    # The closed loop too: groups in different places that are never reported.
    monkeypatch.setattr(search, "P_FALSE", 0.0)
    tracks, log, orig = [], [], SearchPlanner.targets
    monkeypatch.setattr(SearchPlanner, "targets",
                        lambda self, *a: log.append(orig(self, *a)) or log[-1])
    for n_groups in (1, 5):
        log.clear()
        simulate("belief", 5, pd_scale=0.0, deadline=600.0, n_groups=n_groups)
        tracks.append(np.array(log))
    assert tracks[0].shape == (300, 4, 2) and (tracks[0] == tracks[1]).all()


def test_fast_enough_for_the_viewer():
    p, rng = SearchPlanner((0, 100_000, 0, 100_000), 4), np.random.default_rng(0)
    pos, times = rng.uniform(2e4, 8e4, (4, 3)), []
    for _ in range(40):
        t0 = time.perf_counter()
        p.observe(pos, np.zeros(4), np.zeros(4), np.full(4, 900.0), np.ones(4), [None] * 4)
        p.targets(pos, np.zeros(4), np.ones(4), [(5e4, 5e4, 8e3)] * 4)
        times.append(time.perf_counter() - t0)
        pos[:, 0] += 240
    assert np.median(times) < 0.020  # docs/RESCUE_SEARCH.md has the measurements; the slack is for busy machines


def test_belief_search_beats_random_waypoints():
    kw = dict(size=40_000.0, lkp=6000.0, deadline=1200.0)
    got = {m: np.median([simulate(m, s, **kw)[0] for s in range(6)]) for m in ("belief", "random")}
    assert got["belief"] < got["random"]


if __name__ == "__main__":
    benchmark(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
