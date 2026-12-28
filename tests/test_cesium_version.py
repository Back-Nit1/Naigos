"""One Cesium version, named once, and no build tooling behind it.

The repository had three answers to "which CesiumJS is this?": package.json asked
for `^1.145.0`, a committed node_modules held 1.145.0, and the page that actually
runs pinned 1.144 from the CDN. Only the third one was ever executed. The other
two were drift with a 132 MB footprint -- 3907 tracked files that nothing
imported, which two test files had already had to skip by name in order to scan
the tree.

The CDN URL is the source of truth because it is the build the browser loads.
package.json exists to pin the version that URL must use, and these tests are
what keep the two from separating again.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE_JSON = REPO / "package.json"
ASSETS = REPO / "naigos" / "demo" / "assets"
PAGE = ASSETS / "cesium.html"

CDN = re.compile(r"https://cesium\.com/downloads/cesiumjs/releases/([0-9.]+)/([^\"']+)")


def declared_version() -> str:
    return json.loads(PACKAGE_JSON.read_text())["dependencies"]["cesium"]


def cdn_version(npm_version: str) -> str:
    """The release directory on the CDN for an npm version.

    npm requires three components; the CDN publishes `1.145`, not `1.145.0`
    (`/releases/1.145.0/` is a 404). So a `.0` patch is dropped and anything
    else is used verbatim -- Cesium does occasionally ship a patch release, and
    that one would have its own directory.
    """
    return npm_version[:-2] if npm_version.endswith(".0") else npm_version


def test_the_page_loads_one_script_and_stylesheet_from_the_declared_exact_build():
    """package.json names one exact build; a caret range, a second script, or a
    widgets.css from another release each break that."""
    declared = declared_version()
    assert re.fullmatch(r"\d+\.\d+\.\d+", declared), f"expected an exact version, got {declared!r}"
    want = cdn_version(declared)
    for asset in sorted(ASSETS.glob("*.html")):
        urls = CDN.findall(asset.read_text())
        assert urls, f"{asset.name} loads no CesiumJS at all"
        assert {v for v, _ in urls} == {want}, f"{asset.name} vs package.json {declared}: {urls}"
    text = PAGE.read_text()
    scripts = re.findall(r'<script[^>]*src="([^"]+)"', text)
    styles = re.findall(r'<link[^>]*href="([^"]+)"', text)
    assert len(scripts) == 1, f"expected exactly one external script, got {scripts}"
    assert len(styles) == 1, f"expected exactly one external stylesheet, got {styles}"
    assert CDN.match(scripts[0]) and scripts[0].endswith("/Build/Cesium/Cesium.js")
    assert CDN.match(styles[0]) and styles[0].endswith("/Widgets/widgets.css")
