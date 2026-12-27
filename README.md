# Naigos

**Teaching aircraft to get through defended airspace without being able to shoot back.**

Naigos is a research project in multi-agent reinforcement learning. A small group
of aircraft flies across real 3D terrain to reach an objective while radar/SAM
sites, mobile ground units and interceptor drones try to detect, track and shoot
them down. The aircraft learn to survive by where and how they fly.

**Why no weapon?** The question being studied is survivable routing: how much
exposure to accept for how much progress. If an agent could remove threats, it
could sidestep that tradeoff. So the action space is three flight controls (bank,
flight-path angle, throttle) and nothing else, enforced in code
(`config.BLUE_ACTION_NAMES`) and by `tests/test_invariant.py`.

**What counts as success:** compared with flying straight at the objective, fewer
detections and shootdowns, and more objectives reached and aircraft returned.

![Live 3D viewer over Tehran: six aircraft, red threat envelopes and stranded groups, with layers toggled and a follow camera](docs/artifacts/tehran_rescue_3d.gif)

*3D view: threat envelopes, terrain, aircraft trails and stranded groups. Parts
use 3x vertical exaggeration, labelled on screen.*

![Live map view over Tehran: aircraft routes, tracking levels and rescue markers, then a follow camera](docs/artifacts/tehran_rescue_map.gif)

*Map and follow views: top-down routes, red line-of-sight rays and chase camera.*

These recordings (5x speed) show the viewer's rescue mode, not a benchmark. The
policy was trained on Owens Valley and flies Tehran without retraining, with
losses. Rescue mode blends in up to 95% hand-written guidance and searches toward
the groups' true positions. The scenario is notional. Map data: OpenStreetMap
contributors; rendered with CesiumJS.

## Result

The shipped policy (`checkpoints/theatre_1000`, 1000 MAPPO-Lagrangian iterations)
on Owens Valley terrain. Held-out seeds, 48 worlds x 4 aircraft = 192 sorties,
with identical seeds and threat field for all four policies:

|                            | untrained | **trained** | direct route | avoid + low-flying heuristic |
| -------------------------- | --------- | ----------- | ------------ | ---------------------------- |
| sorties surviving          | 0.172     | **0.677**   | 0.240        | 0.646                        |
| objectives reached         | 0.177     | **0.672**   | 0.240        | 0.646                        |
| shootdowns (of 192)        | 133       | **25**      | 134          | 43                           |
| mean detection probability | 0.376     | **0.224**   | 0.268        | 0.157                        |

![Plan view comparing the routes flown by the four policies](docs/artifacts/learning_delta.png)

Raw numbers: [`summary.json`](docs/artifacts/summary.json),
[`summary_cbf.json`](docs/artifacts/summary_cbf.json),
[training curve](docs/artifacts/history.json).

## Discussion

**What worked.** Against the direct route, the trained policy takes 5.4x fewer
shootdowns, reaches 2.8x more objectives and is detected somewhat less (0.268 to
0.224).

**What this does not show.**

- The hand-written heuristic is the real bar. The policy only narrowly beats it
  on survival (0.677 vs 0.646), and the heuristic flies much quieter (detection
  0.157 vs 0.224).
- The policy mostly survives by climbing above short-range engagement ceilings,
  not by hiding behind terrain, which was the intended behaviour.
- It is one seed, one theatre and one route direction.
- The checkpoint was trained on 1500 m terrain cells and evaluated on 500 m
  cells. The reward function has also changed since it was trained.
- The optional safety filter (`--cbf`) removes terrain crashes (15 to 0) but
  drops objectives reached from 0.672 to 0.240, so it is a backstop only. See
  also the [terrain-masking safety findings](docs/terrain-masking-safety-findings.md).

[next-steps.md](next-steps.md) has the diagnosis and the open work.

## Core architecture

```mermaid
flowchart LR
    D["Open data<br/>terrain, atmosphere,<br/>flight tracks"] -->|"research agent:<br/>fetch, hash, cite"| C["components/<br/>cited JSON specs"]
    C --> E["JAX environment<br/>airframe, terrain line of sight,<br/>radar detection, threats"]
    R["Red team<br/>scripted pursuit +<br/>difficulty curriculum"] --> E
    E -->|"local observation"| A["Shared actor<br/>(one per aircraft)"]
    A -->|"bank, climb angle, throttle"| F["Optional safety filter"]
    F --> E
    E -->|"whole scene, training only"| K["Central critic<br/>task value + loss cost"]
    K -->|"MAPPO-Lagrangian update"| A
    E --> V["Replay and live<br/>CesiumJS viewer"]
```

| Part | What it does | Where |
| --- | --- | --- |
| Data | Fetches allowlisted open data and records source, licence and hash for each file | `naigos/research/`, `naigos/data/`, `components/` |
| Environment | Vectorised 3D flight: point-mass airframe, terrain line of sight, radar-equation detection, track and lock | `naigos/env/` |
| Learning | PPO with a shared actor, a central critic and a Lagrange multiplier that prices aircraft loss | `naigos/rl/` |
| Checking | A separate NumPy verifier that rechecks constraints, and an optional HOCBF-QP safety filter | `naigos/rl/verifier.py`, `naigos/rl/cbf.py` |
| Viewing | Logged replays and a live 3D globe. It never feeds back into the simulation | `naigos/demo/` |

## The RL world

| | |
| --- | --- |
| Agents | 4 aircraft sharing one policy, against up to 16 threats |
| Episode | 500 decisions of 2 s each |
| Action | Bank, flight-path angle, throttle |
| Observes | Own state and bearing to the objective, the 6 nearest *sensed* threats, friendly aircraft. A threat hidden by terrain and never tracked is absent |
| Rewarded for | Closing on the objective (not while locked) and arriving |
| Penalised for | Being seen, being locked, time inside lethal range, and above all losing the aircraft |
| Constraint | Aircraft losses per episode, priced by the Lagrange multiplier |
| Opponent | Interceptors lead-pursue what they can track. Detection range, reaction time, speed and threat count get harder as blue improves. A learned opponent is not implemented |

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the repo root.

```bash
# 1. set up
uv venv --python 3.12
uv pip install -e '.[all]'

# 2. fetch the cited terrain and weather (once per theatre; needs network)
uv run naigos-research --aoi owens_valley

# 3. fly the shipped policy and print the results table (~14 s)
uv run python -m naigos.demo.replay --checkpoint checkpoints/theatre_1000

# 4. watch that rollout in 3D
uv run python -m naigos.demo.viewer runs/demo/demo.json --open
```

### Watch it live

```bash
uv run python -m naigos.demo.live --aoi owens_valley \
    --checkpoint checkpoints/theatre_1000 --open
```

The simulation runs continuously at `http://127.0.0.1:8765` (`--port` to change).
No API key is needed. For another theatre, run step 2 with its name first:
`tehran_basin`, `front_range`, `dubai_urban` or `mecca_urban`.

The default `--visual physics` draws the same terrain the radar model used. The
other modes (3D city buildings, photorealistic tiles) are for presentation and
are labelled as not evidence.

For the rescue mission shown in the GIFs:

```bash
uv pip install -e '.[vision]'
./scripts/run_tehran_live.sh
```

This script uses the newest local checkpoint (`--checkpoint auto`), which may not
be the shipped one.

### Train it

```bash
uv run python scripts/train_local.py --iterations 200     # synthetic terrain, quick check
uv run python scripts/train_theatre.py --iterations 1000  # real terrain (~2.5 h on a laptop CPU)

uv run python -m naigos.demo.replay --checkpoint runs/theatre/ckpt_001000
```

Each run records its configuration, device and throughput next to its
checkpoints. Modal GPU training is in the process of being brought into use on a rented A100
GPU. Only a tiny smoke test has run there so far, so there is **no GPU training
result yet**;
see [docs/TRAINING.md](docs/TRAINING.md#train-it-on-a-modal-gpu).

### Test it

```bash
uv run pytest -q    # offline, no GPU
```

## Status

The table above is the only published trained-policy result.

| | |
| --- | --- |
| Real data | Terrain (USGS 3DEP, Copernicus), atmosphere (Open-Meteo), airframe speeds and ceiling (OpenSky) |
| Modelled or assumed | Threat envelopes are generic abstractions. Manoeuvre g-limit (5 g) and tactical climb rate (120 m/s) are assumed |
| Built, no trained result | Diverse routes, recurrent (GRU) actor, fuel and resource world, weather and urban physics, multi-seed protocol, Qwen route-intent planner |
| Not implemented | Learned red team / self-play |
| In progress | Modal GPU training on a rented A100 |
| Not yet run | The scheduled pipeline |

## Guardrail

Threat envelopes are parameterised abstractions built from open physics and
nominal figures for generic classes of system. The repository contains no current
or targeting-grade capability data and does not need any: the research question
depends on the *shape* of the exposure-versus-survival tradeoff. The research
agent's allowlist refuses requests that drift that way
(`naigos/research/allowlist.py::check_request`). Threat placement is random and
models no real air-defence layout.

## Read more

| | |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Repository layout, what is built, what is real versus assumed |
| [docs/VIEWER.md](docs/VIEWER.md) | Live viewer, replay, visual modes, theatres, flags |
| [docs/TRAINING.md](docs/TRAINING.md) | Tests, training, Modal, scheduled pipeline, data rebuild |
| [docs/DATA.md](docs/DATA.md) | Data sources and licences |
| [docs/STACK.md](docs/STACK.md) | Technology stack and cloud pipeline |
| [docs/theatres/](docs/theatres/README.md) | Per-theatre notes |
| [next-steps.md](next-steps.md) | Known gaps and what would break first |
