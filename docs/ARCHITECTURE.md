# Architecture details

Repository layout, what exists beyond the shipped result, and what is real versus
assumed. Start with the [README](../README.md).

## Layout

```
naigos/env/       JAX 3D flight env: airframe, terrain+LOS, detection, threats, obs, spatial hash,
                  resource.py + resource_bank.py (opt-in resource world, frozen resource bank)
naigos/rl/        MAPPO + PPO-Lagrangian, DeepSets+attention nets, HOCBF-QP filter,
                  pure-numpy CMDP verifier, red team, Modal wrapper,
                  runmeta.py (run identity, cost profiles, run status, manifests,
                  writer locks, resume rules, output verification),
                  policies.py (DeepSets v1 / GRU-128 specs and the small ladder factory),
                  protocol_v2.py + experiment_matrix.py (multi-seed protocol, reviewed
                  policy x theatre x seed x resource matrices),
                  trajectory_recording.py (opt-in recorders for rollouts),
                  checkpoint.py (complete recovery state: params, both optimizer
                  states, RNG stream, curricula, history),
                  modal_pipeline.py (the scheduled learning pipeline on Modal)
naigos/pipeline/  cloud learning decisions, stdlib only: snapshots, leases, jobs,
                  config, held-out evaluation, promotion gates, champion pointer
naigos/trajectory/ NumPy-only trajectory schema and NPZ io (no JAX import)
naigos/data/      DEM / airspace loaders (consume the research cache via component specs)
naigos/research/  the research sub-agent: allowlisted fetch -> cache -> cited JSON;
                  aois/<aoi>.json holds the file-defined city theatres
naigos/demo/      replay.py (logged rollouts), live.py + assets/cesium.html
                  (the one renderer: live globe stream and clock-driven replay),
                  viewer.py (that same page exported static, routes inlined),
                  los.py (the refracted LOS ray as a drawable polyline),
                  imagery.py (visual modes: the Sentinel-2 skin, the optional
                  photorealistic one, and urban-presentation, all kept apart
                  from the DEM),
                  urban.py (the bounded, cached OSM city layer -- presentation only),
                  models.py + modelgen.py + assets/models/ (the typed glTF model
                  registry and the generator of its four CC0 models),
                  attitude.py (sim heading/pitch/bank -> Cesium orientation),
                  events.py (visual events, each citing its state transition),
                  camera.py (camera presets, including the city views, and the
                  one scene light),
                  cities.py + cities/<aoi>.json (how each city theatre is
                  presented, and the camera contract its presets must pass),
                  atmosphere.py (allowlisted presentation-only atmosphere profiles),
                  ambience.py (the seeded, fictional conflict-ambience VFX stream),
                  scenario.py (the notional framing and checkpoint disclosure),
                  presentation.py (resolves all of that once per run)
components/       one cited JSON per design decision and per data source
data_cache/       ignored raw fetched bytes + local manifest (sha256, licence, URL, fetch time)
checkpoints/      the shipped trained policy the demo runs from (an Orbax
                  directory, not a pickle file -- see naigos/rl/checkpoint.py)
scripts/          train_local.py (synthetic), train_theatre.py (cited DEM),
                  build_models.py (regenerate / --check the viewer models),
                  convert_checkpoint.py (one-way pickle -> Orbax migration),
                  repo_summary.py (the test count and artifact sizes this
                  README quotes, computed rather than hand-typed),
                  model_ladder.py (expand and price an experiment matrix, inert),
                  run_protocol_v2.py (plan / train-multi / report), benchmark_policy.py,
                  sweep_cbf.py (CBF calibration sweep),
                  modal_runs.py (submit / status / logs / cancel / resume /
                  list / fetch / verify Modal runs), pipeline.py (status / promote /
                  pause / resume / retry / seed for the scheduled pipeline), emit helpers
docs/             DEVLOG.md, DATA.md (provenance), STACK.md, TRAJECTORY_DATA.md,
                  plans/ (resource world, model ladder, Modal readiness), artifacts/,
                  theatres/ (one doc and one provenance doc per city theatre)
tests/            1,773 collected tests (`uv run python scripts/repo_summary.py`
                  to recount); offline, no GPU; fixtures/ holds each city
                  theatre's coarse DEM and viewer terrain grid
```

## What exists beyond the shipped result

The table above is still the only trained-policy result. Everything below is
infrastructure on `main`, built so the next result can be measured honestly.
None of it has produced a published number yet.

| piece                                                                                                                                                                       | state                                                                                                                                                                                     | where                                                                                                                   |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Held-out route bank + diverse training routes                                                                                                                               | implemented; no retrained policy                                                                                                                                                          | [route-generalization](route-generalization.md)                                                                    |
| v2 training protocol (multi-seed, provenance, report)                                                                                                                       | Phase 1 implemented; Phases 2-4 are design                                                                                                                                                | [spec](superpowers/specs/2026-10-09-v2-training-protocol-phase1-design.md), `scripts/run_protocol_v2.py`           |
| Model ladder: DeepSets v1 (shipped) and DeepSets + GRU-128                                                                                                                  | both buildable and checkpointable via `naigos.rl.policies`; GRU has no trained result. Numeric transformer remains a plan; the separate offline Qwen pipeline is listed below             | [model-ladder](plans/model-ladder.md), `scripts/model_ladder.py`                                                   |
| Resource world (`baseline-v0` default, `resource-world-v1/endurance` opt-in): fuel, diversion gates, exclusive L1 outcomes, a frozen resource bank and an L1 trace verifier | implemented and tested; baseline behaviour unchanged                                                                                                                                      | [resource-world](plans/resource-world.md), `naigos/env/resource*.py`                                               |
| Vehicle weather, urban physics and missions (`resource-world-v1/vehicle-weather`, `resource-world-v1/urban-vehicle-weather`)                                                | implemented and opt-in; fast JAX model plus independent NumPy evidence; nonlinear 6-DoF adapter currently fail-closed                                                                     | [architecture](urban-weather-missions.md), `naigos/env/weather.py`, `naigos/env/urban.py`, `naigos/env/mission.py` |
| Experiment matrices over policy x theatre x seed x resource preset                                                                                                          | planner is inert (no Modal, no credentials); unsupported cells are refused before any job                                                                                                 | [model-ladder-matrix](model-ladder-matrix.md)                                                                      |
| Trajectory collection (opt-in, off by default)                                                                                                                              | recorders wired into PPO, evaluators, route/resource banks, pipeline and replay. Qwen preparation can consume completed shards, but no production corpus or trained offline result exists | [TRAJECTORY_DATA](TRAJECTORY_DATA.md), `naigos/trajectory/`                                                        |
| Qwen route-intent planner pipeline                                                                                                                                          | pinned Qwen3-0.6B-Base assets, causal prompt preparation, LoRA training and fixed-label evaluation implemented; branch labels, trained adapter and online result do not exist yet         | [QWEN_PLANNER](QWEN_PLANNER.md), `naigos/planner/`, `scripts/qwen_planner.py`                                      |
| Modal GPU training and scheduled pipeline                                                                                                                                   | audited and fixed locally; **no GPU run yet**                                                                                                                                             | [modal-readiness](plans/modal-readiness.md)                                                                        |

## What is real

| claim                               | status                                                                                                                                                                                                                                                                                                                                                                        |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Terrain                             | Real. USGS 3DEP 30 m over Owens Valley, reprojected to UTM 11N, 345–4077 m of relief in the flown window. Cached, sha256'd, cited.                                                                                                                                                                                                                                            |
| Radar detection                     | Derived from the monostatic radar range equation with Swerling-1 fluctuation. No product data sheet anywhere in the repo.                                                                                                                                                                                                                                                     |
| Atmosphere                          | Real. Open-Meteo pressure profile gives a _measured_ effective-earth factor k = 1.256, not the textbook 4/3.                                                                                                                                                                                                                                                                  |
| Airframe speeds and climb           | Calibrated from 1654 OpenSky ADS-B states.                                                                                                                                                                                                                                                                                                                                    |
| Airframe g-limit and tactical climb | **Assumed**, and labelled `ASSUMED_*` in `theatre_bridge.py`. Civil traffic never manoeuvres hard, so no open civil dataset can supply these.                                                                                                                                                                                                                                 |
| Threat envelopes                    | **Parameterised abstractions** — a range, an altitude band, a reaction latency, a Pd curve. Not a capability database, by design (see the guardrail below).                                                                                                                                                                                                                   |
| Globe terrain                       | Real, and it is the **same surface the model used** — `/terrain` serves the env's own heightmap, verified against `sample_height` to mean 1.65 m. Hillshade is derived from that same array.                                                                                                                                                                                  |
| Globe imagery                       | Real Sentinel-2 optical imagery (Copernicus, via Cesium ion asset 3954) — and **decorative**. A separate layer from the terrain, establishing nothing, never observed by the policy. The optional `--visual photorealistic` mode goes further and replaces the drawn _surface_ with Google's 3D Tiles; it is labelled non-evidential in the config, in the HUD and on stdout. |
| City buildings                      | Real OpenStreetMap footprints and roads (ODbL), extruded to heights from their `height`/`building:levels` tags or a documented fallback — **presentation only** (`--visual urban-presentation`). Never terrain, never radar cover, never read by LOS, detection or the policy.                                                                                                |
| Training                            | Real MAPPO-Lagrangian runs with a reproducible learning curve, on CPU (1000 iterations). Every run records its device, iteration time, throughput and peak memory to `perf.json`. **No GPU run yet, so no GPU or speedup number is claimed anywhere in this repo.**                                                                                                           |
| CBF backstop                        | Implemented and wired behind `--cbf`. On the committed held-out artifact it removes trained-policy terrain losses (15 → 0), but costs objective rate (0.672 → 0.240). QP infeasibility (0.227) is reported, not hidden.                                                                                                                                                       |
| Recurrent actor (GRU-128)           | Implemented and checkpoint-tested, including hidden-state reset on world reroll in the live demo. **Untrained**: no result in this repo comes from it.                                                                                                                                                                                                                        |
| Resource world                      | `baseline-v0` is the default and leaves the shipped checkpoint's pytree contract unchanged (tested). `resource-world-v1/endurance` is opt-in; its envelopes are initial experiment ranges, not calibrated facts.                                                                                                                                                              |
| Vehicle weather + urban missions    | Opt-in deterministic engineering simulation. Gusts are a bounded AR(1) surrogate, obstacle wake is not CFD, and anonymous missions are procedural. The physics obstacle artifact is separate from visual buildings. No learned performance result is claimed.                                                                                                                 |
| 6-DoF validation                    | Deterministic interface and maneuver fixtures are implemented. A real nonlinear run is unavailable/fail-closed until JSBSim 1.2.3 and a hash-pinned generic aircraft model are supplied offline. The fast trainer is not called 6-DoF.                                                                                                                                        |
| Trajectory data                     | Format and recorders are real and tested; recording is off by default and nothing downstream trains on it.                                                                                                                                                                                                                                                                    |
| Learned red / self-play             | **Not implemented.** `LearnedRedStub` raises rather than falling back.                                                                                                                                                                                                                                                                                                        |
