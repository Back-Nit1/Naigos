# Viewer, replay and theatres

Full reference for the live CesiumJS viewer, recorded replays, visual modes and
theatres. Start with the [README](../README.md).

## Watch it live on a globe (CesiumJS)

```bash
# the evidence-grade 3D view: the simulation's own DEM as the terrain mesh,
# Sentinel-2 as the skin if NAIGOS_CESIUM_ION_TOKEN is set, OpenStreetMap if not
export NAIGOS_CESIUM_ION_TOKEN=...        # optional; never put it on the command line
uv run python -m naigos.demo.live --aoi tehran_basin \
    --checkpoint checkpoints/theatre_1000 --visual physics --imagery sentinel2 --open
```

Without the token the same command runs keyless on OpenStreetMap, with the
identical terrain mesh, models and overlays. `--visual physics` is the default
and can be omitted.

**Pick a city.** Three city theatres ship with a dense 3D presentation mode --
Tehran, Dubai and Mecca (see [City theatres](#city-theatres-one-standard-many-files)).
One command each, from the repo root:

```bash
# Tehran
uv run python -m naigos.demo.live --aoi tehran_basin \
    --checkpoint checkpoints/theatre_1000 --visual urban-presentation --camera urban-overview --open

# Dubai
uv run python -m naigos.demo.live --aoi dubai_urban \
    --checkpoint checkpoints/theatre_1000 --visual urban-presentation --camera urban-overview --open

# Mecca (outer districts only; the historic centre is outside the theatre)
uv run python -m naigos.demo.live --aoi mecca_urban \
    --checkpoint checkpoints/theatre_1000 --visual urban-presentation --camera urban-overview --open
```

Add `--ambience conflict_ambience --visual-seed 7` for the fictional distant
flashes and smoke. Swap in `--visual physics` for the evidence-grade terrain
view (for Mecca, with `--camera valley-overview`). On a fresh clone, build a
city's cached data once first:
`uv run naigos-research --aoi <aoi>` then `uv run python -m naigos.demo.urban --aoi <aoi>`.

**Ports.** Every viewer serves on `http://127.0.0.1:8765` unless told otherwise.
To run two cities side by side, give the second one `--port 8766`. If a start
fails with `OSError: [Errno 48] Address already in use`, an earlier viewer still
holds the port: stop it (Ctrl-C in its terminal, or `lsof -ti :8765 | xargs kill`)
or start the new one on another `--port`.

Steps the environment continuously and streams it to CesiumJS over Server-Sent
Events at `http://localhost:8765`, **over real 3D terrain**.

To see what the viewer will draw without opening a browser — terrain source,
resolved imagery, model registry and fallback count, opening camera, and
whether a screenshot would be evidence — add `--smoke-render`. It prints JSON
and exits; it renders nothing and says so (`"rendered_pixels": false`).

On a fresh clone, populate that theatre's ignored raw-data cache first:
`uv run naigos-research --aoi tehran_basin`. [Rebuild the data layer](TRAINING.md#rebuild-the-data-layer) explains
why the cited specs are committed while their raw artifacts are not.

The globe is **two layers, and they are not interchangeable**:

| layer                     | source                                                 | role                                                                                                                |
| ------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| **terrain** — the physics | the simulation's own heightmap, served from `/terrain` | The surface every line-of-sight ray was computed against, and the only elevation data the detection model consumes. |
| **imagery** — the skin    | Copernicus Sentinel-2, Cesium ion asset 3954           | Cosmetic. Makes the scene read as real geography. **No satellite pixel ever enters an observation.**                |

(That table describes the default `--visual physics`. The optional
`--visual photorealistic` mode replaces the surface with Google's 3D Tiles and is
explicitly _not_ evidence — see [below](#three-visual-modes-and-only-one-of-them-is-evidence).)

The split is the point. The globe's relief is _evidence_ — take it from an
imagery provider and the viewer is illustrating terrain masking rather than
demonstrating it, which is a defect this repo already shipped once
([next-steps.md](../next-steps.md) E-9). Press **imagery** in the layer panel to
strip the skin off: the relief, the hillshade and every LOS ray stay exactly
where they were. `tests/test_imagery_layers.py` asserts that no ion _terrain_
provider is ever constructed and that nothing under `naigos/env` or `naigos/rl`
so much as names imagery.

The globe's surface is the simulation's own heightmap, served from `/terrain` and
fed to Cesium through `CustomHeightmapTerrainProvider` — so what occludes on
screen is what occluded in the model, verified to a mean of 1.65 m against the
env's own sampler. Aircraft and threat models are depth-tested: they genuinely
vanish behind ridges, which is the visual proof of the mechanic (press **x-ray**
to show a marker for each through terrain — a model itself cannot be lifted out
of the depth test, so x-ray draws its marker instead). A **LOS ray** is drawn to
whichever threat has the best look at each aircraft, coloured red when the ray
is clear, amber when grazing, and green when a ridge is cutting it. Hillshade is
computed in the browser from that same height array, so the shading cannot
disagree with the geometry.

### What the 3D viewer draws, and what it does not claim

**The DEM determines the physics; models and imagery make that physics legible
and add no hidden tactical input.** Nothing the page draws is read back by the
simulation — `naigos/env` and `naigos/rl` cannot import the demo package, and
tests assert it.

- **Aircraft** are a generic fixed-wing glTF model at each aircraft's simulated
  position, oriented by its simulated attitude: heading (true north), pitch (the
  flight-path angle — the point-mass airframe has no angle of attack) and bank,
  straight off the airframe state. Nothing is inferred from motion, so a banked
  turn is drawn banked and a climb climbing. Replay samples attitude on the
  clock under the same linear, one-sample-per-logged-frame rule as position.
  The outline turns amber while a track builds and red at lock.
- **Threats** are one of three generic models chosen from the kind's own fields:
  a stationary **sensor site** (`speed == 0`), a wheeled **ground vehicle**
  (mobile), or a delta **interceptor drone** (`airborne`). Ground classes stand
  on the simulation DEM height under them, sampled with the env's own
  `sample_height`; movers turn with their simulated heading. A site's sensor
  head or a vehicle's turret slews toward an aircraft only while the threat's
  track matrix says it is tracking that aircraft (the same 25 % track quality
  that turns the HUD amber); otherwise it faces the platform heading. Lethal
  domes and detection rings are drawn as before.
- **Models are larger than life at distance.** They use a minimum pixel size so
  they stay legible from an AOI-wide camera; the anchor point is the simulated
  position, the extent around it is presentation, and a far-off model near a
  ridge can intersect it visually although its anchor is above the surface.
- **Model fallback.** Each glTF is header-checked in the browser before use. Only
  a file that fails is drawn as a point marker, with a one-time HUD warning
  naming it; the normal path never uses markers. `--smoke-render` reports the
  fallback count offline.
- **Camera.** The page opens on **terrain overview** — oblique, looking north
  across the AOI, computed from the AOI's bounds and relief so it frames both
  packaged theatres. **Follow aircraft** is a chase view; **top-down analysis**
  is the old straight-down view, kept for reading routes against envelopes.
- **Vertical exaggeration** (the **relief** button, x1 / x2 / x3) is off by
  default and, while on, a badge on the globe says so. It scales the mesh,
  every aircraft and threat altitude, the envelopes, the LOS rays and the
  hillshade together, so an aircraft above the ground stays above it; the
  simulation always ran at x1.
- **Lighting.** One fixed sun (north-west, 45°) shades both the DEM hillshade
  and the models, rather than the clock's real sun — a replay's fixed epoch is
  night over both AOIs.
- **Visual events are a visualisation of the simulated outcome.** The HUD event
  log lists `detected`, `lock_acquired`, `terrain_masked` and `shot_down`, each
  derived from an existing state transition and carrying it as its cause
  (`naigos/demo/events.py`). For a shootdown only, a short stylised streak runs
  from the threat the kill is attributed to (largest term of that step's kill
  hazard) to where the env resolved it, followed by an impact flash — both
  starting after the outcome, never before. **No projectile or missile is
  simulated**, and nothing about the effect feeds back into reward, detection,
  lock, actions or the verifier. Replay shows each effect at the same logged
  frame on every play and scrub; live shows it once. **effects** turns the
  drawing off; the log stays.
- **Assets.** The four models are generated by `naigos/demo/modelgen.py`,
  committed under `naigos/demo/assets/models/` and dedicated to the public
  domain (CC0-1.0); source, licence, scale and axes are recorded in
  [`naigos/demo/assets/models/README.md`](../naigos/demo/assets/models/README.md).
  Nothing is fetched from a model CDN at runtime. This is a legible rendering of
  Naigos's generic simulation — it has no real-world ballistic or targeting
  realism and depicts no real platform.

To scrub a recorded rollout on the same globe:

```bash
uv run python -m naigos.demo.live --aoi owens_valley --replay runs/demo/demo.json --open
```

Recordings are tagged with their theatre; replaying one against a different AOI
is refused rather than silently relocating the sortie to the wrong continent. This is a **live simulation, not a replay**:
a worker thread runs `NaigosEnv` forever with the trained policy, and aircraft
are re-tasked through `env.respawn` the instant a sortie ends, so the theatre
never empties. Cumulative counters (sorties launched, objectives reached, shot
down, terrain and out-of-bounds losses, success rate) accumulate as it runs.

```bash
--aoi owens_valley     # the other theatre
--speed 60             # sim seconds per wall-clock second (default 10)
--blue 6 --threats 14  # cohort and threat-field size
--red-level 0.6        # red curriculum difficulty, 0-1
--cbf                  # run the HOCBF-QP backstop
--reroll 1200          # re-draw the threat field every N sim seconds
--visual physics       # default. photorealistic (Google 3D Tiles) or urban-presentation (the city); see below
--camera urban-overview  # terrain-overview | urban-overview | street-canyon | follow-aircraft | analysis-topdown
--ion-token <token>    # Sentinel-2 imagery skin via Cesium ion (or set NAIGOS_CESIUM_ION_TOKEN)
--imagery sentinel2    # base-layer skin; use --imagery osm to force the keyless one
--port 8765
--smoke-render         # print what would be drawn (JSON) and exit; renders nothing
```

**No Cesium ion token is needed.** Without one the viewer uses keyless
OpenStreetMap imagery; with one it uses Copernicus Sentinel-2 imagery via Cesium
ion. That choice is cosmetic: in both cases the relief is the simulation's own
heightmap from `/terrain`, not provider terrain. The imagery toggle makes this
separation visible in the browser.

### Three visual modes, and only one of them is evidence

`--visual` picks between three whole postures. They differ in what the drawn
surface _is_, and what stands on it, which is why this is a mode and not another
imagery option:

| `--visual`              | surface                                                           | on it                                                                                | skin                                | evidence?                                               |
| ----------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------- | ------------------------------------------------------- |
| `physics` **(default)** | the simulation's own DEM, from `/terrain`                         | nothing                                                                              | Sentinel-2 or OpenStreetMap         | **yes** — what occludes on screen occluded in the model |
| `photorealistic`        | Google Photorealistic 3D Tiles (their geometry)                   | Google's buildings                                                                   | the tileset's own texture, over OSM | **no**                                                  |
| `urban-presentation`    | Google 3D Tiles with a credential; otherwise the simulation's DEM | Google's buildings, or extruded OpenStreetMap buildings and roads from a local cache | OSM                                 | **no**                                                  |

Photorealistic is the better-looking globe and it establishes nothing. Google's
3D Tiles bring their own geometry — buildings, trees, provider relief — so the
surface stops being the modelled one, and terrain masking is illustrated rather
than demonstrated. That is the defect this repo already shipped once
([next-steps.md](../next-steps.md) E-9), which is why it is offered as an explicitly
labelled presentation mode instead of a prettier default: `VisualConfig` carries
`evidence_grade` as a field, the viewer shows a banner that only leaving the mode
removes, and the fallback direction is one-way — photorealistic degrades to
physics when its credentials are missing, never the reverse.

```bash
uv run python -m naigos.demo.live --aoi tehran_basin --visual photorealistic --open
```

Needs a Cesium ion token (ion asset 2275207) or a Google Maps Tiles API key.
Without either it prints why and runs `physics`.

### The city: `--visual urban-presentation`

A dense 3D Tehran: rooflines, streets and height variation in the foreground,
with the Alborz rising behind the basin, and the simulation's aircraft, threat
models and effects drawn over it exactly as in physics mode. It works with no
credentials at all. Dubai and Mecca use the same mode (commands
[above](#watch-it-live-on-a-globe-cesiumjs)); the Tehran specifics below apply
to each with its own urban box, cache and counts, listed in its notes.

```bash
# One-time local visual data build; no influence on simulation physics
uv run python -m naigos.demo.urban --aoi tehran_basin

# Dense-city presentation mode
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 \
  --visual urban-presentation --camera urban-overview --open

# The same terrain as the physics model; use for LOS evidence
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 \
  --visual physics --camera urban-overview --open

# A self-contained replay of a Tehran recording, city layer embedded
uv run python -m naigos.demo.viewer <tehran demo.json> --visual urban-presentation --open
```

The mode has two ways to get its buildings:

1. **Provider path.** With `NAIGOS_CESIUM_ION_TOKEN` or
   `NAIGOS_GOOGLE_MAPS_API_KEY` set, it draws Google Photorealistic 3D Tiles
   through the same mechanism, attribution and warning banner as
   `--visual photorealistic`. The HUD says **provider buildings active** only
   once the tileset has loaded a tile _and_ put it on screen, based on what the
   renderer observed (`tileLoad` and `tileVisible`). A token being present, or the
   tileset object existing, does not count. If the tiles fail, the page falls
   back to the local layer.
2. **Local cached path.** Otherwise, it draws OpenStreetMap building footprints,
   extruded, and major-road centrelines draped on the terrain, over the
   simulation's own DEM. This is a real Cesium 3D geometry layer: 36,662 buildings
   and 12,144 road pieces for central and northern Tehran, not a background image.

If there is neither a credential nor a local cache, the mode starts in a
labelled **urban data unavailable** state. No buildings are drawn, and the HUD
says so.

**What it does not claim.** Building geometry is presentation only. It is not
terrain, not radar cover, and it is never read by LOS, detection or any
simulation result. `naigos/env` and `naigos/rl` cannot import it, and a test
enforces that. Building occlusion is render-only and defaults **off**: buildings
are drawn see-through and every marker sits on top, so no building can hide an
aircraft and look like a blocked radar line. The **building occlusion** toggle
makes buildings opaque, and while it is on the HUD says the occlusion is
render-only. `evidence_grade` is `false` in this mode, and a banner says so for
as long as the mode is on. For evidence about terrain masking, use `--visual physics`.

**Where the data comes from.** `naigos.demo.urban` sends one bounded Overpass
query to `overpass-api.de`. That host is allowlisted as `osm_urban_visual` in
`naigos/research/allowlist.py`, licensed ODbL 1.0. The query is limited to a
documented urban box inside the AOI (`URBAN_BOUNDS`: 51.30–51.50 E,
35.66–35.81 N), a server-side timeout and maxsize, and a 160 MB client cap. It
asks for civilian buildings only: military-tagged buildings and anything inside
`landuse=military` are excluded, plus motorway-to-tertiary roads. Everything is
cached under `data_cache/visual/urban/tehran_basin/`, outside the research
manifest:

- the raw response, byte for byte
- the derived browser payload
- `provenance.json`: URL, query digest, fetch time, sha256 of both files, licence

A second run makes no network call. `--offline` refuses to fetch, and `--force`
refetches. The browser payload carries only three things:

- exterior rings (quantised to 1e-6°, delta-encoded)
- one height per building
- a 3-class road type

No names, no tags, no OSM ids. Heights follow one deterministic rule: a valid
`height` tag, else `building:levels` × 3.2 m, else a documented fallback by
building tag and footprint area (1–6 storeys). Malformed, open,
self-intersecting, degenerate and out-of-bounds footprints are rejected and
counted, and an empty result is an error rather than an empty layer. **Credit:**
buildings and roads © OpenStreetMap contributors, ODbL, shown on screen wherever
they are drawn. The data cache is git-ignored, so no OSM-derived data is committed.

**Performance.** For a normal laptop browser:

- The page builds the nearest 14,000 buildings first.
- More chunks load near wherever the camera settles, up to 90,000.
- Chunks beyond max(16 km, 3× camera height) are hidden.
- Geometry is built in CesiumJS's web workers, and the main thread hands over at
  most 1,600 footprints per task.

In headless Chrome on software WebGL (SwiftShader), the first 14,000 buildings
were built and drawable about 8 s after page load. `NAIGOS_VIEW.urban()` reports
the counts and timings in any browser.

**Cameras.** `urban-overview` (the default in this mode) is an oblique view
into the city, looking north-north-east up the slope to the Alborz; a theatre
with a city config (`naigos/demo/cities/<aoi>.json`) declares its own, checked
against the DEM and its protected zones (see [City theatres](#city-theatres-one-standard-many-files)).
`street-canyon` is low and close among the rooftops. `follow-aircraft` and
`analysis-topdown` behave as in physics mode. All five are in every mode's HUD.

`--smoke-render` reports the city configuration without rendering anything:

- mode and evidence grade
- imagery
- requested vs actual geometry source
- provider readiness (never "active" server-side)
- local cache ID and hash
- building and road counts
- camera preset
- model fallback count
- building occlusion state

### City theatres: one standard, many files

Every city theatre -- Tehran, and any added beside it -- is presented under one
shared standard, documented in [docs/theatres/](theatres/README.md):

- **Framing.** The HUD opens with `scenario: notional contested-airspace simulation` and says whether the checkpoint was trained on this theatre or is
  flying it **zero-shot**. The shipped checkpoint was trained on Owens Valley, so
  every city view says zero-shot.
- **Atmosphere.** `--atmosphere auto` gives a presentation mode the theatre's
  own allowlisted profile (sun, sky tint, capped haze, heat shimmer); physics
  keeps its neutral, evidence-mode light.
- **Fictional ambience.** `--ambience conflict_ambience` (presentation modes
  only; physics refuses it) adds recurring distant flashes, smoke and dust as an
  art-directed VFX stream, deterministic from `--visual-seed`, exported with a
  replay, labelled fictional on screen, and provably unable to reach the
  simulation. It is not a munition, strike or damage model, and nothing is hit.
- **Protected zones.** A theatre's AOI definition can declare boxes that are
  kept out of visual-data extraction, cameras, effects and rendering.

A theatre is added by adding files -- an AOI definition, a city config, a
terrain fixture, its docs and tests -- never by editing a shared table. File-
defined theatres build in isolation: `naigos-research --aoi <aoi>` writes only
`components/aoi/<aoi>/` and `docs/theatres/<aoi>/DATA.md`, never the top-level
components or `docs/DATA.md`. The list of theatres is `docs/theatres/`.

### Credentials, and why Sentinel-2

```bash
export NAIGOS_CESIUM_ION_TOKEN=<your ion token>        # or CESIUM_ION_TOKEN
export NAIGOS_GOOGLE_MAPS_API_KEY=<your maps key>      # or GOOGLE_MAPS_API_KEY
```

Explicit environment variables, and nothing else — no config file, no dotenv, no
discovery. Read at startup and substituted into the page at serve time. **Never
hardcoded, never committed** — a test scans every tracked file we author for
JWT-shaped secrets and fails if one appears. `--ion-token` only overrides the
variable for a single run, and there is deliberately no flag for the Google key:
a key on argv is a key in the shell history.

Nothing token-shaped is retained anywhere. `VisualConfig` — the public
configuration object the server prints, serves at `/scene` and hands to the page
— records only _whether_ each credential was found, so it can be logged or pasted
into an issue without leaking one. Each credential reaches the browser through
exactly one substitution point, which is what makes "is there a secret in this
response" a grep rather than an audit.

Sign up for the **free Cesium ion Community tier** at
[ion.cesium.com](https://ion.cesium.com); it covers individual and
non-commercial use, which is what this is.

**Not Cesium's default imagery.** That default is Bing Aerial — third-party
commercial data, metered by session, under Microsoft's terms rather than
Cesium's. Sentinel-2 is ESA/Copernicus open data: free to _use_, not merely free
to look at. For a portfolio project that removes the licensing question rather
than answering it.

**Attribution**, required by Cesium ion's Content Usage guide: _Contains modified
Copernicus Sentinel data. Imagery served by Cesium ion, asset 3954._ CesiumJS
emits the authoritative per-provider credit into its own credit display
bottom-right, which the viewer deliberately leaves visible; the HUD restates it
so a screenshot carries it too.

`--reroll` matters more than it looks. Aircraft respawn but the threat layout
did not, so a long session was reporting a single draw: one benign layout showed
a 100% success rate against 40.8% measured across seven draws. The threat field
is now re-rolled on a cadence and the viewer rebuilds its envelopes to match.

### Theatres

| AOI            | terrain                                                                                                                                                                                                                     | DEM source        |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| `owens_valley` | Sierra crest / valley floor, 345–4077 m                                                                                                                                                                                     | USGS 3DEP 30 m    |
| `tehran_basin` | Central Alborz over an urban basin. North third mean 2880 m, south third mean 1202 m — 3.5 km of relief over ~15 km, a steeper gradient than Owens Valley                                                                   | Copernicus GLO-30 |
| `dubai_urban`  | Flat Gulf-coast city and inland dunes, 81 x 37 km, -17 to 205 m. Almost no terrain masking: the radar horizon (curvature over the measured refraction) carries the geometry. [Notes](theatres/dubai_urban.md)          | Copernicus GLO-30 |
| `mecca_urban`  | Rugged Hijaz foothills and outer districts west of the city, 50 x 59 km, 9–765 m. The Masjid al-Haram precinct and the pilgrimage venues lie outside the box and are protected zones. [Notes](theatres/mecca_urban.md) | Copernicus GLO-30 |

Each AOI has its own component snapshot under `components/aoi/<name>/`, so
running the research agent for one theatre cannot silently invalidate a
checkpoint trained on another. The two city theatres are file-defined
(`naigos/research/aois/<aoi>.json`); each also has its own notes and
provenance doc under [docs/theatres/](theatres/README.md).

**The shipped checkpoint was trained on Owens Valley.** Everything shown on
Tehran, Dubai and Mecca is zero-shot transfer, and every city view says so in
its HUD. Tehran holds up (40.8% success against a ~22% direct-route baseline on
that theatre); the Dubai and Mecca figures in their notes are 32-sortie samples.
No city number here is a trained-on-that-city number. See
[next-steps.md](../next-steps.md) E-4.

Georeferencing is verified against published landmark elevations rather than
assumed: central Tehran and the Mehrabad apron agree with the DEM to 26–66 m,
and the Tochal massif peaks at 3956 m against a published 3964 m. A test asserts
this and a companion test perturbs the UTM zone to prove the check has teeth.

**Threat placement over any AOI is randomly spawned and parameterised**, exactly
as it is everywhere else in this project. Nothing here models any real
air-defence disposition, and the guardrail below applies unchanged.

## Watch a recorded rollout

The trained policy ships with the repo (`checkpoints/theatre_1000`, 1.8 MB),
so nothing has to be trained to see it fly.

```bash
uv venv --python 3.12
uv pip install -e '.[all]'

# Needed once on a fresh clone: fetch the raw cited inputs used by the theatre.
uv run naigos-research --aoi owens_valley

# 1. fly the rollouts and log them          (~14 s)
uv run python -m naigos.demo.replay --checkpoint checkpoints/theatre_1000

# 2. build the 3D replay and open it        (instant; served on 127.0.0.1)
uv run python -m naigos.demo.viewer runs/demo/demo.json --open
```

That gives you an **animated 3D replay on the globe, over the real Owens Valley
DEM**: the simulation's own heightmap as the terrain surface, translucent red
domes for the lethal engagement envelopes, the threat models (sites, vehicles,
drones) and the four aircraft models flying the exact positions — and attitudes
— they were logged at. Aircraft outlines turn amber then red as a threat's track
on them hardens, a track stops where its aircraft was lost, and a logged
shootdown is marked where it happened (see the event caveat above).
Recordings made before the 3D schema carry no attitude and are refused with a
regenerate instruction rather than drawn wings-level.

It is the same page `naigos.demo.live` serves, with the three routes it would
fetch inlined — so the artifact and the live viewer are one renderer, not two.

Controls: drag to orbit, scroll to zoom. Play, pause, scrub and playback rate are
Cesium's own animation and timeline widgets at the bottom of the window; the bar
above them switches between untrained / trained / direct route / avoid+nap on the
same seeds. Aircraft positions are interpolated between logged samples for
display — linearly, at the simulation timestep, with an aircraft's track ending
at the step it was lost on — while every number in the HUD is read off the
nearest logged frame, because there is no such thing as an interpolated
shootdown.

The page is a single self-contained HTML file — no build step, the four models
inlined as data URIs, and the only external requests the pinned CesiumJS CDN
build and the keyless map tiles. It carries no
credential: the export resolves its visual config with no ion token, which lands
on keyless OpenStreetMap over the simulation's own DEM, so it renders the same
for everyone and is still evidence-grade. Switching policies mid-playback is the
learning delta: same terrain, same threat field, same seeds, different policy.

**Serve it, don't double-click it.** Opened from the filesystem (`file://`), the
browser refuses to start the web workers CesiumJS builds the terrain mesh in,
and the globe never draws — aircraft and envelopes float over black space. The
page now says so when opened that way. `--open` serves the folder on
`127.0.0.1` for you; any static server works too.

**On a city theatre.** Record on the theatre, then export with the city layer
embedded (and, if wanted, the fictional ambience, generated once from the seed
and baked into the file so every play shows the same effects):

```bash
uv run python -m naigos.demo.replay --checkpoint checkpoints/theatre_1000 \
    --aoi dubai_urban --worlds 8 --world 1 --out runs/dubai_urban
uv run python -m naigos.demo.viewer runs/dubai_urban/demo.json \
    --visual urban-presentation --ambience conflict_ambience --visual-seed 7 --open
```

`--world` picks which of the rolled-out worlds the replay draws; the printed
table covers all of them. The recording carries its checkpoint's training
theatre, so the replay's HUD says **zero-shot** for every city.

**Prebuilt copy:** [`docs/artifacts/replay.html`](artifacts/replay.html) is
the same page, already built from the shipped checkpoint. Serve it and skip
both steps: `python -m http.server -d docs/artifacts 8766`, then open
`localhost:8766/replay.html`.

### Just the numbers

Step 1 on its own prints the comparison table and writes the static plan view.
It rolls out four policies — **untrained**, **trained**, the **naive direct
route** and a **hand-written avoid+nap heuristic** — on identical seeds over the
identical threat field, then writes `runs/demo/learning_delta.png` (the plan view
shown in the README) and `demo.json` (the raw logged trajectories the
viewer reads).

```
  metric                      untrained        TRAINED   direct route      avoid+nap
  ----------------------------------------------------------------------------------
  sorties surviving               0.172          0.677          0.240          0.646
  objectives reached              0.177          0.672          0.240          0.646
  shootdowns                        133             25            134             43
  terrain losses                     14             15             12             25
  out-of-bounds losses               12             22              0              0
  mean detection prob             0.376          0.224          0.268          0.157
  mean track quality              0.448          0.250          0.318          0.196

  vs the naive direct route:
    shootdowns          134 -> 25   (5.4x better)
    objectives reached  0.240 -> 0.672   (2.8x better)
    detection prob      0.268 -> 0.224
```

Nothing in it is scripted. Every track is a real `env.rollout`, the untrained
side is a freshly initialised network rather than a strawman, and the run is
deterministic — the same command reproduces these numbers exactly.

Useful flags:

```bash
--worlds 96        # more episodes (default 48 worlds x 4 aircraft = 192 sorties)
--cbf              # add the HOCBF-QP safety backstop; see the CBF row below
--synthetic        # synthetic terrain instead of the cited 3DEP DEM
--seed 1234        # a different held-out seed set
```

With `--cbf`, the same held-out evaluation shows the backstop's tradeoff against
the trained policy: terrain losses 15 → **0**, but survival 0.677 → 0.568,
objectives 0.672 → **0.240**, out-of-bounds losses 22 → 60, and shootdowns
25 → 23. QP infeasibility is **0.227**. The conservative filter closes corridors
the learned policy can use, and some envelope/boundary combinations have no
feasible filtered action. It is a backstop, not the plan.
