# Daytona CPU sandboxes

Modal keeps GPU work (training, inference). Daytona takes CPU-only fan-out work.
So far that is one thing: the CBF margin sweep.

## Run it

`DAYTONA_API_KEY` goes in the environment or the git-ignored `.env`. The SDK is
supplied by `uv run --with`, so `pyproject.toml` and `uv.lock` are unchanged.

```bash
D="uv run --no-project --with daytona==2.22.0 python scripts/daytona_sweep.py"
$D bench                                   # one sandbox; do this first
$D run --sandboxes 100 --seeds 64 --minutes 20
$D cleanup                                 # delete anything labelled app=naigos-sweep
$D merge --out runs/daytona/<run>          # re-pool saved job files
```

Results land in `runs/daytona/<timestamp>/` (git-ignored): one JSON per job and
`summary.csv`, pooled per grid cell and arm.

## What it does and does not do

- Sandboxes get `git archive HEAD`. **Uncommitted changes are not tested.**
- The sweep flies on generated terrain, not the Tehran DEM, so `data_cache/` is
  not uploaded.
- It uses `checkpoints/theatre_1000`.
- It does not train, and does not touch Modal or its Volume.

## Cost and safety

- Daytona "cores" are 2 vCPUs each. On demand: $0.101/core-hour, $0.0162/GiB-hour
  (daytona.com/pricing, 2026-12-29).
- 100 sandboxes x 2 cores x 4 GiB is about $27/hour. `run` refuses to start if
  the worst case exceeds `--max-usd` (default 25).
- Each sandbox is deleted on exit and also carries a server-side lifecycle
  timeout with `on_timeout: delete`. Outbound network is blocked.
- Account limits read on 2026-12-29: 100 concurrent sandboxes, 64 cores and
  32 GiB per sandbox, no total CPU cap, no project budget set.
- One image, `naigos-sweep-<hash of pins>`, stays in the account for reuse.

## First run: 2026-12-29, code 8215d48

8,400 jobs, no errors, about 16 minutes on 100 sandboxes (400 vCPUs), roughly
$8 estimated from list prices. 168 cells, 3,200 seeds (12,800 sorties) per cell
and arm. Bench: 6-12 s per 16-seed job, peak 0.7 GiB.

Means over all cells:

| outcome | with CBF | without |
|---|---|---|
| survival (= objective) | 0.133 | 0.289 |
| shot down | 0.361 | 0.610 |
| timeout | 0.312 | 0.005 |
| out of bounds | 0.194 | 0.087 |
| QP infeasible | 0.264 | n/a |

On this checkpoint and commit the filter prevents shootdowns but roughly halves
mission success, mostly by turning sorties into timeouts and boundary exits.
Raising the margin from 0 to 4000 m cuts shootdowns from 0.51 to 0.23 while
survival stays flat to slightly worse (0.135 to 0.126).

**Treat these as provisional.** They were measured before the in-progress
changes to `naigos/rl/cbf.py` and the environment were committed. Rerun after
that lands. This is not a safety guarantee, real or simulated.

## Ideas rejected for now

- CPU rollout workers feeding Modal PPO: the env, line-of-sight and CBF solver are
  JAX and run next to the policy.
- Terrain preprocessing: mostly one-off, and the sim reads no precomputed
  visibility grids.
- CesiumJS demo hosting: `live.py` binds `127.0.0.1`.

Next candidates: CPU training seeds and ablations (wait for the reward fixes;
the three-run review rule in `AGENTS.md` applies), then checkpoint evaluations.
