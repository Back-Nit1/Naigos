# City theatres

Every theatre here is a **notional contested-airspace simulation** over real
terrain. It is not a digital twin and it makes no claim about any real force,
facility, event or current condition. Blue aircraft are evasive only and carry
no weapon; red ground and air entities are the project's generic, procedurally
generated hazards, drawn at random per seed and re-rolled -- never placed from
real-world data or at named locations. No city shown here is a battlefield.

## Theatres

| theatre | what it is | notes |
| --- | --- | --- |
| `tehran_basin` | a dense basin city under a 4 km ridge (built-in AOI) | [tehran_basin.md](tehran_basin.md) |
| `dubai_urban` | a flat Gulf-coast city and its inland dunes, 81 x 37 km | [dubai_urban.md](dubai_urban.md) |
| `mecca_urban` | the rugged foothills and outer districts west of the city, 50 x 59 km; the historic centre is outside the box | [mecca_urban.md](mecca_urban.md) |
| `nyc_harbor` | New York Harbor and its shores, 46 x 49 km, with a 5 x 5 km Lower Manhattan **physics-grade urban obstacle** sub-box | [nyc_harbor.md](nyc_harbor.md) |
| `los_angeles_basin` | the coastal basin and its ranges, 57 x 55 km, with a 6 x 6 km Downtown **physics-grade urban obstacle** sub-box | [los_angeles_basin.md](los_angeles_basin.md) |

The shipped checkpoint was trained on `owens_valley`, so every one of these is
flown zero-shot, and each HUD says so.

Run any of them (from the repo root):

```bash
uv run python -m naigos.demo.live --aoi <aoi> \
  --checkpoint checkpoints/theatre_1000 --visual urban-presentation --camera urban-overview --open
```

Each viewer serves on `http://127.0.0.1:8765` by default. Pass `--port 8766`
(or any free port) to run a second city alongside; `Address already in use`
means an earlier viewer still holds the port -- stop it (`lsof -ti :8765 | xargs
kill`) or pick another port.

The [city viewer guide](../city-viewer-refresh.md) covers aircraft and replay
controls, the optional detailed terrain and aerial imagery, localhost
verification, and the implementation's Git status.

## The file layout

One theatre, one set of files. Nothing below is a shared table, so a theatre
developed on its own branch merges without touching another's files.

| file | what it is | who writes it |
| --- | --- | --- |
| `naigos/research/aois/<aoi>.json` | the AOI box, rationale, bounds policy, protected zones | hand-written, reviewed |
| `components/aoi/<aoi>/*.json` | the cited component snapshot the env reads | `naigos-research --aoi <aoi>` |
| `docs/theatres/<aoi>/DATA.md` | the theatre's provenance doc | `naigos-research --aoi <aoi>` |
| `naigos/demo/cities/<aoi>.json` | how the theatre is presented: urban box, atmosphere, cameras, ambience regions | hand-written, reviewed |
| `tests/fixtures/viewer_grid_<aoi>.npz` | the viewer's terrain grid, for offline camera and georeference tests | `scripts/make_viewer_grid_fixture.py --aoi <aoi>` |
| `components/aoi/<aoi>/data.urban_obstacles.json` | *only if the AOI declares `urban_physics`*: cites and hashes the obstacle artifact | `naigos-research --aoi <aoi>` |
| `tests/fixtures/urban_physics_root/urban_physics/<aoi>/<id>/` | *same*: a committed copy of that artifact, for offline tests | copied from `data_cache/urban_physics/` |
| `docs/theatres/<aoi>.md` | this theatre's own notes: bounds, sources, commands, limitations | hand-written |
| `tests/test_theatre_<aoi>.py` | the theatre's own checks (landmarks, zones, configuration) | hand-written |

`tests/test_city_presentation.py` and `tests/test_city_page.py` hold every
city config to the shared standard automatically, and
`tests/test_theatre_urban_physics.py` does the same for every AOI that declares
`urban_physics`; a new theatre adds its files and changes no test.

## Physics urban obstacles versus presentation buildings

A theatre may declare an `urban_physics` block in its AOI file: a sub-box and a cell
size. It then needs a **physics-grade urban obstacle artifact** -- a versioned,
hashed raster of structure tops built from public-domain lidar
([contract](../contracts/urban-obstacles-v1.md)) -- and **fails closed without it**.
That artifact is the only urban geometry the simulation may collide with. The OSM
city layer (`naigos.demo.urban`) and provider tiles are presentation only, in a
different cache (`data_cache/visual/`, never `urban_physics/`), and never stand in for
it. The viewer's HUD names four surfaces separately: physics terrain, physics urban
obstacles, presentation-only local buildings, presentation-only provider buildings.
`--visual physics` draws the artifact itself; every other mode reports it as
"not drawn" and never as physical.
`/scene` carries `physics_urban` (schema, hashes, resolution, coverage; no paths or tokens), a
physics export embeds the obstacle surface and a presentation export only its status, and a
missing artifact reads **UNAVAILABLE** with nothing drawn in its place. Add `--smoke-render` to
any command to print what would be drawn, including the four surfaces, without a browser.

## Sources every theatre shares

Per-theatre docs list only their own terrain, lidar and footprint inputs. These four are the same everywhere:

| input | source | licence |
| --- | --- | --- |
| atmosphere | Open-Meteo forecast at the AOI centre | CC BY 4.0 |
| civil airfields | OurAirports | public domain |
| flight envelope | OpenSky (shared calibration sample) | OpenSky terms, non-commercial |
| city layer (visual only) | OpenStreetMap via Overpass, `naigos.demo.urban` | ODbL 1.0 -- (c) OpenStreetMap contributors |

## Commands, for any theatre `<aoi>`

```bash
# Research: DEM, atmosphere, civil airfields -- allowlisted, cached, cited.
# Credentials never go in arguments. A second run makes no network call.
uv run naigos-research --aoi <aoi>

# The bounded, visual-only city cache (OSM buildings and roads). Presentation only.
uv run python -m naigos.demo.urban --aoi <aoi>

# Evidence-grade terrain/LOS viewer (the simulation's own DEM).
uv run python -m naigos.demo.live --aoi <aoi> \
  --checkpoint checkpoints/theatre_1000 --visual physics --camera urban-overview --open

# Dense city presentation; never LOS evidence. Add the fictional ambience if wanted.
uv run python -m naigos.demo.live --aoi <aoi> \
  --checkpoint checkpoints/theatre_1000 --visual urban-presentation \
  --camera urban-overview --ambience conflict_ambience --visual-seed 7 --open

# Record a rollout on the theatre, and export a self-contained replay.
uv run python -m naigos.demo.replay --checkpoint checkpoints/theatre_1000 --aoi <aoi> --out runs/<aoi>
uv run python -m naigos.demo.viewer runs/<aoi>/demo.json --visual urban-presentation \
  --ambience conflict_ambience --visual-seed 7 --open

# What the viewer would draw, without a browser.
uv run python -m naigos.demo.live --aoi <aoi> --visual urban-presentation --smoke-render
```

## What the standard guarantees

**Bounds and zones.** The AOI is a documented rectangle; its `bounds_policy`
says how it was chosen and what it leaves out. Protected zones are boxes the
project stays out of, each with the consumers that enforce it:

| policy | enforced by |
| --- | --- |
| `extraction` | `naigos.demo.urban`: no footprint with a vertex inside is kept; roads are cut at the edge. Also `naigos.research.sources.urban_physics`: those cells of the obstacle artifact are no-data (unknown), never open air |
| `airfield` | `naigos.research.sources.airports`: no start point inside |
| `camera` | `naigos.demo.cities`: no preset sits in, aims at or frames it; the page keeps the free camera out and turns the chase camera away |
| `ambience` | `naigos.demo.ambience`: no effect originates within the zone, its buffer and a 1.5 km margin |
| `render_cutout` | the page: covered on the imagery and clipped out of provider 3D tiles |

**Cameras.** Every city declares `urban_overview` and `street_canyon`, and may
declare `coastal_corridor` or `valley_overview`. Each is checked before the page
sees it: above the simulation DEM (300 m for overviews, 60 m for street views),
a sight line the terrain does not cut, camera and target inside the city's safe
region (on land, inside the theatre), and no protected zone within 30 km inside
a 55 degree half-angle of the heading. `follow-aircraft` and `analysis-topdown`
are available everywhere.

**Atmosphere.** A profile from the allowlist in `naigos/demo/atmosphere.py`:
sun direction, light colour, sky tint, capped fog, a depth-aware haze veil and
optional heat shimmer. Physics keeps `neutral` unless one is named. Profiles are
renderer constants; the cited `data.atmosphere` component is what the physics
uses, and it is untouched.

**Fictional ambience.** `--ambience conflict_ambience` (opt-in, presentation
modes only) draws recurring distant flashes, smoke columns, dust bursts and
sparks. It is an art-directed VFX stream, not a munition, strike, target or
damage model. Every effect is a pure function of the visual seed, the setting
and the time bucket; its origin comes from a synthetic value-noise mask inside
the city's coarse, hand-drawn open-land regions, clear of the urban core,
every protected zone and every aircraft and threat. The stream is capped (at
most 10 per minute, 3 per 10 s bucket, 12 at once), exported with a static
replay, drawn on the replay clock, labelled fictional on screen, and dropped to
a still rendering under `prefers-reduced-motion`. Nothing in it can reach the
simulation: `tests/test_city_page.py` steps the env with and without it and
compares every state leaf.

**Framing.** The HUD's first line is `scenario: notional contested-airspace
simulation`, and the second says whether the checkpoint was trained on this
theatre or is flying it zero-shot. The same block is in `/scene`, in every
recording and in every export.

## What a city never does

- use real conflict data, current events, news imagery or live data;
- place anything at, or name, a real military site, a religious site, a
  pilgrimage venue, a hospital, a school, or any other sensitive location;
- render civilians, crowds, casualties, damage, flags or religious or political
  symbols;
- let a building, an effect or a haze setting enter LOS, detection,
  observations, rewards, training data or the verifier.
