"""Ridge-approach recoverability in the simulator: real airframe.step + real cbf.filter_action."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from naigos.env import airframe as af_mod
from naigos.env import terrain as T
from naigos.env.config import G0, EnvConfig, TerrainConfig
from naigos.rl import cbf as C

CELL, NX = 1500.0, 128
X0, TOP, AGL0 = 30 * CELL, 1500.0, 300.0
base = EnvConfig()
tcfg = TerrainConfig(nx=NX, ny=8, cell=CELL)
cfg = __import__("dataclasses").replace(base, terrain=tcfg)
af = cfg.airframe
cbf = C.CBFConfig(enable_envelope=False, enable_bounds=False)
none3, none1 = jnp.zeros((1, 3)), jnp.zeros((1,))


@jax.jit
def filt(hmap, a, st):
    safe, feas = C.filter_action(cbf, cfg, hmap, a, st.pos, st.psi, st.gamma, st.phi, st.speed,
                                 none3, none1, none1.astype(bool))
    need = C._terrain_constraint(cbf, cfg, hmap, st.pos, st.psi, st.speed, st.gamma)
    lim = jnp.minimum(af.gamma_max, jnp.arcsin(jnp.clip(af.roc_max / st.speed, -1, 1)))
    return safe, feas, need > lim + 1e-6


step = jax.jit(lambda st, a, h: af_mod.step(af, st, a, h))


def run(speed, slope, dt, a1, use_cbf):
    xs = np.arange(NX) * CELL
    hmap = jnp.asarray(np.tile(np.clip((xs - X0) * slope, 0, TOP), (8, 1)), jnp.float32)
    f = jnp.float32
    st = af_mod.AircraftState(jnp.array([X0 - 6000.0, 5250.0, AGL0], f), f(speed), f(0), f(0), f(0), f(3000))
    a2 = 2 * (speed - af.v_stall) / (af.v_max - af.v_stall) - 1
    nominal = jnp.array([0.0, a1, a2], f)
    end_x = X0 + (TOP / slope if slope else 0) + 3000
    dense_min, env_loss, sat, infeas, peak_n, n = 1e9, False, 0, 0, 1.0, 0
    while float(st.pos[0]) < end_x and n < 800:
        a = nominal
        if use_cbf:
            a, feas, s = filt(hmap, nominal, st)
            infeas += int(not feas)
            sat += int(s)
        for _ in range(2):  # cfg.substeps
            new = step(st, a, dt / 2)
            p = st.pos + jnp.linspace(0, 1, 60)[:, None] * (new.pos - st.pos)
            dense_min = min(dense_min, float(jnp.min(p[:, 2] - T.sample_height(hmap, tcfg, p[:, 0], p[:, 1]))))
            peak_n = max(peak_n, 1 + abs(float(new.speed * (new.gamma - st.gamma))) / (dt / 2) / G0)
            st = new
        agl = float(st.pos[2] - T.sample_height(hmap, tcfg, st.pos[0], st.pos[1]))
        n += 1
        if agl < af.floor_agl:  # exactly what the env checks
            env_loss = True
            break
    return dict(min_agl=dense_min, loss=env_loss, missed=(dense_min < af.floor_agl) and not env_loss,
                sat=sat, infeas=infeas, peak_n=peak_n)


rows = []
for speed, slope, dt, a1 in itertools.product((100, 180, 300), (0.1, 0.2, 0.35, 0.6), (0.5, 1.0, 2.0, 4.0), (0.0, -1.0)):
    for use in (False, True):
        rows.append(dict(speed=speed, slope=slope, dt=dt, a1=a1, cbf=use, **run(speed, slope, dt, a1, use)))

print("dt=2 (default), CBF on")
print("speed slope cmd   minAGL loss sat_steps reported_infeasible peak_g")
for r in rows:
    if r["dt"] == 2.0 and r["cbf"]:
        print(f"{r['speed']:5} {r['slope']:5} {r['a1']:4} {r['min_agl']:8.0f} {r['loss']!s:5} {r['sat']:5} {r['infeas']:5} {r['peak_n']:8.1f}")
for key in ("dt", "slope", "speed"):
    print(f"\nby {key}: (cbf, value) losses/runs, missed, runs-with-saturation, max peak_g")
    for use in (False, True):
        for v in sorted({r[key] for r in rows}):
            g = [r for r in rows if r["cbf"] == use and r[key] == v]
            print(use, v, f"{sum(r['loss'] for r in g)}/{len(g)}", sum(r["missed"] for r in g),
                  sum(r["sat"] > 0 for r in g), round(max(r["peak_n"] for r in g), 1))
print("\ntotal reported infeasible:", sum(r["infeas"] for r in rows))
