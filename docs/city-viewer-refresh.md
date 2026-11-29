# City viewer refresh and implementation record

This work covers the Naigos agent-input review, a proposed camera-driven search-and-rescue experiment, and the Cesium viewer refresh shared by Dubai, Los Angeles, Mecca, New York Harbor, and Tehran. The viewer uses the existing live simulation and replay interfaces.

## Branch and worktree status

Git status as checked on November 29, 2026. The viewer implementation and its tests are uncommitted changes in the repository's primary `main` worktree. The work has no feature branch, commit, pull request, or push. The agent-input and graphics research were delivered in conversation and are recorded here for reference.

| Git reference | Relationship to this work |
| --- | --- |
| Local `main` | The viewer edits started at `95a76e3`. The separately developed search-and-rescue vision changes are `e5dd488`, `50b8f56`, `c1cd836`, and `95a76e3`. Their documentation landed at `ab984e3`. |
| Local tracking ref `origin/main` at `f5375cb` | Reference used for the ahead count. The viewer work remains local. |
| `perf/city-efficiency` at `46d1652` | Earlier city viewer performance work, merged into `main` at `64e5da0`. It established the existing 30 fps and 2× MSAA defaults. |
| `feature/us-city-theatres` at `a3215fc` | Existing theatre branch checked out in a separate worktree. This refresh uses the shared city configurations on `main`. |

The implementation changes are in [`cesium.html`](../naigos/demo/assets/cesium.html), [`live.py`](../naigos/demo/live.py), and the new [`terrain_detail.py`](../naigos/demo/terrain_detail.py). Test changes cover the [terrain grid and on-demand route](../tests/test_terrain_detail.py), [provider fallback](../tests/test_visual_renderer.py), [pinned browser assets](../tests/test_geodetic_live.py), and [replay export](../tests/test_viewer_export.py).

## Open a city locally

Run from the repo root with the normal theatre data cache and checkpoint. Replace `tehran_basin` with `dubai_urban`, `los_angeles_basin`, `mecca_urban`, or `nyc_harbor` to open another city. The server defaults to `127.0.0.1:8765`. Pass `--port 8766` for a second viewer. [City data and setup](theatres/README.md)

```bash
uv run python -m naigos.demo.live --aoi tehran_basin \
  --checkpoint checkpoints/theatre_1000 --visual physics \
  --camera urban-overview --open
```

Use **Overview**, **Follow**, **Map**, **City**, or **Street** to change the camera. Click a flight row or aircraft model to follow that aircraft. The selected trail is brighter, and the flight list shows altitude, tracking level, or its terminal status. **Analysis and layers** holds the detailed counters, optional overlays, and data sources. **Recent events** shows the latest recorded changes in the live view.

To inspect a saved rollout through the live server, use the recording's theatre and pass `--replay runs/<aoi>/demo.json` to the command above. In replay, switch flight policies at the same playback time or click a **Key moments** button to pause at that recorded frame and select the associated aircraft. Standalone HTML exports share the interface and replay controls and carry the compact simulation terrain. [Replay export commands](../README.md#watch-a-recorded-rollout)

The live server serves the matching CesiumJS build, styles, workers, and assets under `/cesium/` when the pinned npm build is present in the checkout. Otherwise it uses the pinned CDN URLs in the HTML template. Online imagery still requires access to its provider. The default 30 fps cap and 2× MSAA settings come from the earlier city performance work.

## Terrain and imagery

The underlying issue was a combination of elevation detail and texture detail. In the inspected Owens Valley recording, simulation elevation points were 500 m apart. The viewer exported a 512 × 512 grid and sampled it into 64 × 64 Cesium tiles. Interpolation can smooth that surface, while terrain shapes absent from the source grid require finer elevation data. Aerial photographs provide surface texture, and shaded relief helps show the shape of slopes. [Simulation terrain export](../naigos/demo/live.py) · [Cesium imagery controls](https://cesium.com/learn/cesiumjs/ref-doc/ImageryLayer.html)

- **Tile selection.** The old refinement cap returned zero geometric error. CesiumJS 1.145 also uses that value for imagery selection, and the pinned calculation produced imagery level zero before provider constraints. The viewer now retains positive geometric error and uses tile availability and child masks to cap native terrain tiles. [CesiumJS 1.145 imagery selection](https://github.com/CesiumGS/cesium/blob/1.145/packages/engine/Source/Scene/ImageryLayer.js#L794)
- **Basemaps and lighting.** City map colors are toned down and satellite imagery uses a lighter hillshade blend. **Aerial imagery** is an opt-in USGS National Map layer in Los Angeles, New York Harbor, and Owens Valley. It restores the previous basemap if enough tile requests fail. The existing Sentinel-2 source remains available through Cesium ion in eligible modes. [USGS imagery services](https://www.usgs.gov/faqs/what-are-urls-imagery-services-national-map-and-are-they-cached-or-dynamic) · [ESA Sentinel-2](https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-2_high-resolution_and_multispectral)
- **Detailed terrain.** Live and server-hosted replay pages opened in `--visual physics` offer the control when the theatre's component snapshot points to a cached GeoTIFF. The first `/terrain-detail` request resamples the raster to the view bounds using Rasterio and caches one 1024 × 1024 signed 16-bit grid, a 2 MiB response. The browser preserves the simulation surface outside coverage and blends the extra detail at the edge. Higher native tile levels are restricted to the view bounds. **Simulation terrain** restores the original surface. The detail banner and source list identify the alternate surface as presentation terrain. [Terrain sampler](../naigos/demo/terrain_detail.py)
- **Photorealistic 3D Tiles.** Existing opt-in provider tiles are released when the user returns to the simulation globe. The existing cache and overflow settings apply while the tileset is active. The simulation surface remains available locally for fallback. [Cesium tileset cache](https://cesium.com/learn/cesiumjs/ref-doc/Cesium3DTileset.html) · [Naigos urban geometry routing](urban-geometry-routing.md)

At verification time the workspace had source GeoTIFFs for Dubai, Mecca, and Tehran. Los Angeles and New York Harbor used the compact terrain in the browser checks. Once their cited rasters are cached, the common renderer can offer the same terrain control there.

The graphics research also identified an offline-generated [quantized-mesh tile pyramid](https://github.com/CesiumGS/quantized-mesh) and [USGS 3DEP lidar-derived elevation](https://www.usgs.gov/3d-elevation-program/about-3dep-products-services) for future close-range geometry work. The current prototype uses the bounded height grid. Peak memory, time to first usable view, and live RL throughput under graphics load still need a controlled comparison using the same overview and chase paths.

## How agents get input

At reset and after each step, `NaigosEnv.observe()` builds numeric inputs for each aircraft. These contain its flight state, bearing and range to the current objective, nearby friendly aircraft, and contacts filtered by simulated range, line of sight, and tracking state. Optional mission modes also expose current-stage position, dwell progress, and time remaining. The policy turns those inputs into bank, flight-path angle, and speed commands. Some contact fields are taken directly from simulator state after the contact passes the sensing checks. Cesium displays the resulting flight. [Observation construction](../naigos/env/obs.py) · [Environment loop](../naigos/env/flight_env.py) · [Live policy loop](../naigos/demo/live.py)

The interview phrase *classic visioning models* most likely meant classical computer vision. OpenCV can apply rules to camera pixels, such as finding a bright-colored patch and outlining it. MediaPipe's object detector can run a trained model that returns labels, scores, and boxes. In that context a *class* is a label such as `person`. The proposed starting experiment was one simulated search area and a hidden distress marker, with a downward camera producing a candidate sighting. A mission controller would decide whether to revisit the candidate, report it, or keep searching. Time to a correct report, location error, false reports, and fuel used would measure the result. This proposal preceded the separate CSAR implementation listed in the branch record. [OpenCV contours](https://docs.opencv.org/4.10.0/d4/d73/tutorial_py_contours_begin.html) · [MediaPipe Object Detector](https://developers.google.com/mediapipe/solutions/vision/object_detector) · [Naigos mission state](urban-weather-missions.md#missions-and-terminal-outcomes) · [CSAR implementation](VISION_CSAR.md)

## Verification record

- The viewer and theatre suite passed 223 tests with two skips. The final focused terrain, renderer, and Cesium version suite passed 47 tests. The regression tests cover grid orientation, missing raster coverage, lazy generation and reuse, and restoration of the simulation globe after a provider failure.
- Local Chrome replay checks used city fixtures with local Cesium assets and test imagery for all five cities. They confirmed aircraft selection, the top-down view, and seeking to a recorded event. The Tehran detailed-terrain check used its cached raster and confirmed both the alternate surface and restoration of the simulation surface.
- A separate localhost run of the real Tehran live server confirmed the detailed-terrain response was 2,097,152 bytes. Chrome loaded the locally served Cesium build, drew the globe canvas, showed six aircraft, and advanced the simulation clock.
