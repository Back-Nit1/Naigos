# Testing, training and data

Full reference for the test suite, local and Modal GPU training, the scheduled
pipeline and the data layer. Start with the [README](../README.md).

## Verify it

```bash
uv run pytest -q                    # the whole suite; no network or GPU (count: scripts/repo_summary.py)
uv run pytest tests/test_invariant.py -q      # blue has no weapon
uv run pytest tests/test_verifier_cmdp.py -q  # constraints, pure NumPy
uv run pytest tests/test_data_chain.py -q     # manifest -> sha256 -> spec -> env
uv run pytest tests/test_city_presentation.py tests/test_city_page.py -q   # the city standard
uv run pytest tests/test_theatre_dubai_urban.py tests/test_theatre_mecca_urban.py -q
```

The suite runs offline. Tests that need the research cache skip cleanly if
`data_cache/` is absent; the city theatres build their env from committed
fixtures (`tests/fixtures/dem_<aoi>.npz`, `viewer_grid_<aoi>.npz`), so their
checks run on a fresh clone. The page's pure JavaScript helpers are executed
under `node` and compared with their Python twins when node is installed.

## Train it

```bash
# synthetic ridged terrain: fast, no cache needed.
uv run python scripts/train_local.py --iterations 200

# the cited 3DEP DEM. This is the path any reported number must come through.
uv run python scripts/train_theatre.py --iterations 1000 --envs 64 --steps 128

# with the safety backstop active during evaluation
uv run python scripts/train_theatre.py --iterations 1000 --cbf

# frozen notional city stress case; no live weather request
uv run python scripts/train_theatre.py --aoi nyc_harbor --city-scenario harbor_crosswind --iterations 1

# offline urban hot-loop benchmark against an already validated artifact
uv run python scripts/bench_urban_physics.py <urban-artifact-directory>
```

Checkpoints and `history.json` land in `runs/<name>/`. The committed result came
from `scripts/train_theatre.py --iterations 1000 --envs 64 --steps 128`
(~2.5 h on a laptop CPU). Point the demo at any checkpoint it produces:

```bash
uv run python -m naigos.demo.replay --checkpoint runs/theatre/ckpt_001000
```

`env_from_theatre` **raises** rather than silently falling back to synthetic
terrain, so a run cannot quietly believe it used a real DEM when it did not.

### What a run costs, and on what

Every run writes three files next to `history.json`, so a curve, the cost of
producing it and the fate of the job that produced it cannot drift apart:

- `run.json` — written **once**. Profile, sizes, seed, theatre, git commit and
  whether the tree was dirty, plus the device the run actually got. Pointing a
  _different_ configuration at an existing run directory is refused rather than
  allowed to interleave two runs' checkpoints.
- `perf.json` — device and backend, first-iteration wall time labelled as
  compile-plus-one-step, median and p90 seconds per iteration, env-steps/s,
  how many times the curriculum forced a recompile and what that cost, and peak
  device memory (null on CPU, which does not report it — an unmeasured quantity
  is not a measured zero). On a resumed run it also carries `resumed`,
  `resumed_from_iteration` and the resume chain, because its timings then cover
  only the resumed segment.
- `manifest.json` — the mutable companion to `run.json`, and the reason
  `run.json` can stay immutable: Modal job id, run name, submitted/started/
  finished timestamps, requested GPU, the backend and device actually obtained,
  code commit, status, termination reason, and one entry per attempt. A remote
  run that times out records _why_ here without its identity record changing.

Checkpoints (`ckpt_NNNNNN/`, an Orbax directory -- see next-steps.md G-3) carry
the policy where the demo has always read it, plus a `recovery` block holding
everything needed to continue training —
both optimizer states, the multiplier's optimizer state, the RNG key, the
curriculum state and the history so far.

Measured on this laptop CPU at `--envs 32 --steps 64`: **0.54 s/iteration,
3.8k env-steps/s**, first iteration 3.4 s of which nearly all is XLA compile.
Your machine's numbers are in your own `perf.json`; nothing here is transcribed
by hand.

Verify any run, local or remote, with the same command:

```bash
uv run python scripts/modal_runs.py verify runs/theatre
```

It reports the failures that otherwise look like success: a run truncated by a
timeout, two runs interleaved into one directory, a real-theatre run with no
provenance, a dirty working tree, and a run that was launched on a GPU but
executed on CPU.

### Train it on a Modal GPU

**No GPU run has happened yet, so this repo contains no GPU throughput number
and no speedup claim.** Every measured number in it is from CPU. What exists is
the path, the instrumentation that would produce one, and the operational
scaffolding that lets a long run survive the laptop being closed — see
[next-steps.md](../next-steps.md) C-1.

#### The flow, in order

```bash
# 1. authenticate. Nothing is stored in this repository.
uv pip install modal
modal token new          # writes ~/.modal.toml, which is gitignored

# 2. publish the app. A detached run must belong to a deployed app -- Modal
#    tears down an ephemeral one the moment the client exits.
modal deploy -m naigos.rl.modal_train

# 3. submit the smoke run. Returns immediately with a job id.
uv run python scripts/modal_runs.py submit --profile smoke

# 4. verify it. This is the gate: --profile short/full is refused until a smoke
#    run has verified against this same commit.
uv run python scripts/modal_runs.py status <run-name>
uv run python scripts/modal_runs.py logs   <run-name>

# 5. submit the real run, detached. You can close the laptop after this returns.
uv run python scripts/modal_runs.py submit --profile short

# 6. come back later and inspect it.
uv run python scripts/modal_runs.py status <run-name>

# 7. fetch and verify the artifacts.
uv run python scripts/modal_runs.py fetch <run-name>

# 8. only if it stopped early: continue from the last checkpoint.
uv run python scripts/modal_runs.py resume <run-name>
```

In CI, export `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` instead of running
`modal token new`. Two tests scan every tracked file and fail if a credential
appears — one for Modal-token literals (`tests/test_run_metadata.py`), one for
anything the log redactor would mask, which also covers `*_TOKEN=`, `*_API_KEY=`
and JWT-shaped values (`tests/test_run_status.py`). Everything the remote
worker writes into its log on the shared Volume is redacted on the way in. The
image uploads only `naigos/`, `components/` and `data_cache/` — no dotfiles, no
`.env`, no shell profile. `run.json` never captures `os.environ`.

#### Review the first three full runs

After the verified smoke test, submit three full runs with different seeds.
The detached launcher and model ladder share three reservations per clean
revision. A running job occupies its slot. A repeat smoke test on the same
revision keeps the existing reservations. Resume an interrupted run under
its original name to finish that slot.

```bash
python scripts/modal_runs.py review
```

Compare peak and final objective completion at their respective difficulty
levels. Look for high raw survival alongside stalled timeouts and little
progress. Inspect the traces for repeated turns, then record the evidence
before changing training behavior. The decision requires all three final
checkpoints and verified evaluations. Use `continue` to allow more full runs
or `change` to keep this revision on hold while preparing the next one.

```bash
python scripts/modal_runs.py review --decision continue --notes "Describe the evidence and decision"
```

The decision and metrics live in the shared Modal submission dictionary.
Direct calls to the worker need the same review before further training.

#### Detached, not backgrounded

`submit` calls `.spawn()` on the deployed function. The call goes into Modal's
queue and is executed by Modal's infrastructure; the returned call id is the
stable job identifier and nothing about the job depends on the local process
afterwards. `modal run -m naigos.rl.modal_train --profile smoke` still works and
is still the shortest way to watch a traceback arrive while debugging the image,
but it holds the job open only for as long as the local entrypoint lives.

#### The smoke run, and what it actually proves

The smoke profile exists because the failures that only appear remotely should
surface in minutes, not six hours in. It answers six questions by name and
records each answer in the run's manifest, so a smoke run that "completed"
without proving one of them does not arm the gate:

| check            | what it rules out                                                                 |
| ---------------- | --------------------------------------------------------------------------------- |
| `image`          | the remote image built but cannot import the training stack                       |
| `gpu_backend`    | JAX silently resolved CPU — the way a CPU number gets published as a GPU number   |
| `data_cache`     | the cited cache did not travel with the image, so the theatre would be fabricated |
| `volume_write`   | the Volume is not mounted or not writable, so nothing survives the container      |
| `checkpoint`     | a checkpoint was written but does not read back with recovery state               |
| `artifact_fetch` | the run directory is not complete enough to retrieve and verify                   |

```bash
uv run python scripts/modal_runs.py submit --profile smoke   # 3 iterations, minutes
uv run python scripts/modal_runs.py submit --profile short   # 200 iterations
uv run python scripts/modal_runs.py submit --profile full    # 3000 iterations
```

| profile | iterations | worlds x steps | terrain cells | checkpoint every | what it is for                                                      |
| ------- | ---------- | -------------- | ------------- | ---------------- | ------------------------------------------------------------------- |
| `smoke` | 3          | 16 x 32        | 1500 m        | 3                | prove the image, the GPU, the cache mount and the Volume in minutes |
| `short` | 200        | 128 x 128      | 500 m         | 50               | a readable learning curve and a throughput number                   |
| `full`  | 3000       | 256 x 128      | 500 m         | 200              | the run [next-steps.md](../next-steps.md) C-2 asks for                 |

`short` and `full` run at 500 m cells, the fidelity every published number is
measured at.

#### Run status you can act on

`status` merges two sources, because neither is trustworthy alone. The manifest
on the Volume is written by the worker and is the only thing that knows how far
training got — but a container that is killed never gets to update it, so a
stale `running` is its normal failure mode. Modal's call state knows the
container is gone but not whether anything was persisted first.

| state       | meaning                                                                                     |
| ----------- | ------------------------------------------------------------------------------------------- |
| `queued`    | submitted, no container yet                                                                 |
| `running`   | a worker is writing, with a recent heartbeat                                                |
| `completed` | the worker finished and said so                                                             |
| `timed_out` | the job exceeded its timeout; artifacts committed so far survive                            |
| `failed`    | the worker raised, or the job was reaped                                                    |
| `cancelled` | stopped on purpose (`modal_runs.py cancel`)                                                 |
| `unknown`   | no heartbeat for an hour and Modal reported nothing — a claim the evidence does not support |

`resumable` is reported alongside as a separate flag, not as a seventh state: a
run can be timed out _and_ resumable, or failed and _not_ resumable because it
died before its first checkpoint. It means recovery state exists on the Volume,
which is a different question from how the run ended.

Every run also carries a `manifest.json` recording the Modal job id, the run
name, submission/start/finish timestamps, the requested GPU, the backend and
device it actually got, the code commit, the termination reason, and one entry
per attempt.

#### Resuming

Checkpoints carry complete recovery state: both sets of network parameters, both
optimizer states, the Lagrange multiplier _and its optimizer state_, the RNG
key, the iteration, the red-curriculum level, the measured rates that drive the
reward curriculum, and the accumulated history. Dropping any one of them turns a
"resume" into a differently-configured continuation that still reports as one
run — dropping Adam's moments alone is effectively a learning-rate change at the
splice point.

```bash
uv run python scripts/modal_runs.py resume <run-name>
uv run python scripts/train_local.py --out runs/local --resume     # locally
```

Resume loads the most recent _valid_ checkpoint from the run's own Volume
directory — walking backwards, because the newest file is exactly the one a
killed container was most likely mid-write on — and continues from the next
iteration. It is refused if the code commit, profile, seed, theatre, agent
counts, terrain fidelity, batch shape or declared length differ from what
`run.json` records; accepting one of those requires naming it:

```bash
uv run python scripts/modal_runs.py resume <run-name> --override-resume code.commit
```

`run.json` stays immutable throughout. Everything a resumed run writes says so:
`perf.json` carries `resumed`, `resumed_from_iteration` and the full resume
chain, and every `history.json` row produced after the splice carries
`resumed_from_iteration` too.

An interrupted-and-resumed run reaching bit-identical state to an uninterrupted
one is a test, not a claim (`tests/test_resume.py`).

#### Budget defaults

| knob               | default     | why                                                                                                                                                                                                                                               |
| ------------------ | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU                | `A100`      | the card being rented for training;         the bottleneck is expected to be the batched rollout, which `perf.json` will confirm or refute                                                                                                         |
| timeout (long)     | 6 h         | `NAIGOS_MODAL_TIMEOUT_S`                                                                                                                                                                                                                          |
| timeout (smoke)    | 30 min      | `NAIGOS_MODAL_SMOKE_TIMEOUT_S` — a hung plumbing check must not bill six hours                                                                                                                                                                    |
| retries            | **0**       | `NAIGOS_MODAL_RETRIES`. Modal's retry restarts from scratch, so an automatic retry of a long run pays for the same iterations twice and puts a second writer in one run directory. Resume is an operator decision made against a named checkpoint |
| checkpoint cadence | per profile | the ceiling on how much GPU time a crash can destroy                                                                                                                                                                                              |

`--gpu` is not a flag because Modal fixes it at decoration time; set
`NAIGOS_MODAL_GPU` before `modal deploy`.

Run directories are unique (`<profile>-s<seed>-<timestamp>`), the Volume is
committed after every history, perf and checkpoint write, and a run directory
takes a writer lock — `history.json` is rewritten whole at each eval boundary, so
two writers do not merge, the later one erases the earlier.

### Keep learning with the laptop closed

`naigos/rl/modal_pipeline.py` deploys a scheduled pipeline onto Modal: a daily
snapshot of the allowlisted inputs, a nightly candidate trained on it (only if
the snapshot is new), held-out evaluation with the independent verifier, and a
promotion decision. **Deploying is the only step that needs this machine**;
the crons then run on Modal's infrastructure with every client closed.

```bash
modal deploy -m naigos.rl.modal_pipeline       # once, from a clean tree
uv run python scripts/pipeline.py seed         # once: first snapshot from the cited cache
uv run python scripts/pipeline.py status       # later, from any clone with Modal credentials
uv run python scripts/pipeline.py promote <candidate-id> --approver <name>
uv run python scripts/pipeline.py pause --reason "..."   # a config version; crons skip costly work
```

Promotion is **shadow by default**: an eligible candidate is recorded, and the
champion pointer moves only when an operator promotes it (which re-validates
and re-runs the evaluation) or the versioned config explicitly sets
`auto_promote: true`. Gates, cadence, idempotency, retention and rollback are
documented in [docs/STACK.md](STACK.md#cloud-learning-pipeline). As with
the GPU path above, **no remote run of it has happened yet** ([next-steps.md](../next-steps.md) P-1).

## Rebuild the data layer

The cited component specs are committed; raw bytes and the local cache manifest
under `data_cache/` are deliberately gitignored. A fresh clone needs the
relevant cache populated before it can run a real theatre. The env reads specs
rather than the cache directly, but `env_from_theatre` refuses to fabricate
terrain if the spec's referenced raw artifact is missing. To populate or rebuild
it (the only step that touches the network):

```bash
uv run naigos-research --aoi owens_valley      # fetch -> cache -> cited specs
uv run naigos-research --aoi front_range       # a second theatre
uv run naigos-research --skip-flights          # skip the slow OpenSky sampling
uv run naigos-research --aoi dubai_urban       # a file-defined city theatre
uv run python -m naigos.demo.urban --aoi dubai_urban   # its visual-only city layer
uv run naigos-research --refresh-docs          # only the licence tables in docs/DATA.md
```

City theatres are defined by a file each (`naigos/research/aois/<aoi>.json`) and
build in isolation: they write only `components/aoi/<aoi>/` and
`docs/theatres/<aoi>/DATA.md`, never the top-level components or `docs/DATA.md`.
The city layer lives under `data_cache/visual/urban/<aoi>/`, outside the research
manifest; `--offline` refuses to fetch and `--force` refetches.

Idempotent: a second run hits the cache and changes nothing. AOI-scoped artefacts
carry a bbox fingerprint in the filename so changing the AOI cannot silently
reuse the wrong terrain.
