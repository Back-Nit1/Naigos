#!/usr/bin/env python
"""Fan the CBF margin sweep out over Daytona CPU sandboxes. See docs/DAYTONA.md.

    uv run --no-project --with daytona==2.22.0 python scripts/daytona_sweep.py bench
    uv run --no-project --with daytona==2.22.0 python scripts/daytona_sweep.py run --sandboxes 100 --minutes 20
    uv run --no-project --with daytona==2.22.0 python scripts/daytona_sweep.py cleanup

Sandboxes get `git archive HEAD` only, never the working tree. Each one runs
`scripts/sweep_cbf.py` for one grid cell and one batch of seeds at a time.
`merge` pools the batches. Every sandbox is deleted on exit, and Daytona deletes
it anyway when its lifecycle timeout fires, so a dead laptop cannot leave one
billing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LABELS = {"app": "naigos-sweep"}
# The versions in uv.lock.
PINS = ("jax==0.11.1", "jaxlib==0.11.1", "flax==0.12.9", "optax==0.2.8", "distrax==0.1.9",
        "orbax-checkpoint==0.12.4", "numpy==2.4.6", "pyproj==3.7.2")
BUNDLE_PATHS = ("naigos", "scripts/sweep_cbf.py", "components", "checkpoints", "pyproject.toml")
MARGINS = (0, 500, 1000, 1500, 2000, 3000, 4000)
THREATS = (4, 8, 12, 16)
RED_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
FIRST_SEED = 20_000
# On-demand $/hour from daytona.com/pricing, 2026-12-29. A core is 2 vCPUs.
USD_PER_CORE_H, USD_PER_GIB_H = 0.101, 0.0162

# Runs sweep_cbf.py and reports the peak memory it needed.
WRAPPER = """
import resource, runpy, sys
sys.argv = ["scripts/sweep_cbf.py"] + sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (0, None):
        raise
print("PEAK_RSS_MIB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
"""


def build_jobs(batches: int, seeds: int) -> list[dict]:
    """Batch first, then cell: stopping early still leaves every cell covered."""
    return [
        {"batch": b, "margin": m, "threats": t, "red": r, "base_seed": FIRST_SEED + b * seeds}
        for b, m, t, r in itertools.product(range(batches), MARGINS, THREATS, RED_LEVELS)
    ]


def merge(payloads: list[dict]) -> list[dict]:
    """Pool seed batches: one row per cell and arm, weighted by sorties."""
    groups: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
    for p in payloads:
        for row in p["cells"]:
            c = row["cell"]
            for arm, metrics in row["arms"].items():
                groups[(c["margin"], c["n_threat_active"], c["red_level"], arm)].append(
                    (p["rollout"]["sorties_per_arm"], metrics))
    out = []
    for (margin, threats, red, arm), batches in sorted(groups.items()):
        n = sum(w for w, _ in batches)
        out.append({"margin_m": margin, "n_threats": threats, "red_level": red, "arm": arm, "sorties": n,
                    **{k: sum(w * m[k] for w, m in batches) / n for k in batches[0][1]}})
    return out


def usd_per_hour(sandboxes: int, cores: float, gib: float) -> float:
    return sandboxes * (cores * USD_PER_CORE_H + gib * USD_PER_GIB_H)


def client():
    from daytona import Daytona, DaytonaConfig

    key = os.environ.get("DAYTONA_API_KEY")
    env_file = REPO / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "DAYTONA_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        sys.exit("DAYTONA_API_KEY is not set (environment or .env)")
    return Daytona(DaytonaConfig(api_key=key)).v2


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def ensure_image(d) -> str:
    from daytona.v2 import ImageBuilder

    name = "naigos-sweep-" + hashlib.sha256(" ".join(PINS).encode()).hexdigest()[:10]
    try:
        image = d.images.get(name)
    except Exception:  # noqa: BLE001 - not built yet
        print(f"building image {name} (first run only)", flush=True)
        image = d.images.build(ImageBuilder.debian_slim("3.12").pip_install(*PINS), name=name)
    d.images.get(image.id, wait="ready", timeout=900)
    return name


def make_sandbox(d, image: str, bundle: bytes, a, lifetime_s: int):
    from daytona.v2 import Resources

    sb = d.create(
        image,
        resources=Resources(cpu=a.cores, memory_mib=a.gib * 1024),
        labels=LABELS,
        lifecycle_policy={"timeout_seconds": lifetime_s, "on_timeout": "delete"},
        network_policy={"block_all": True},
        persistent=False,
        wait_seconds=60,
    )
    try:
        if sb.state != "started":
            sb.wait(timeout=180)
        sb.fs.write_bytes("/tmp/bundle.tgz", bundle)
        r = sb.exec("mkdir -p /tmp/naigos && tar xzf /tmp/bundle.tgz -C /tmp/naigos", timeout=120)
        if r.exit_code != 0:
            raise RuntimeError(f"unpack failed: {r.output[-500:]}")
        sb.fs.write_text("/tmp/wrapper.py", WRAPPER)
    except BaseException:
        d.delete(sb)
        raise
    return sb


def run_job(sb, job: dict, a, timeout_s: float) -> tuple[dict, str, float]:
    cmd = (f"python /tmp/wrapper.py --checkpoint checkpoints/theatre_1000 --margin {job['margin']} "
           f"--threats {job['threats']} --red-level {job['red']} --n-seeds {a.seeds} "
           f"--base-seed {job['base_seed']} --out /tmp/out.json")
    t0 = time.time()
    r = sb.exec(cmd, cwd="/tmp/naigos", timeout=timeout_s + 30, execution_timeout=timeout_s,
                env={"PYTHONPATH": "/tmp/naigos", "JAX_PLATFORMS": "cpu",
                     "JAX_COMPILATION_CACHE_DIR": "/tmp/jaxcache"})
    if r.exit_code != 0:
        raise RuntimeError(f"exit {r.exit_code}: {r.output[-1500:]}")
    return json.loads(sb.fs.read_text("/tmp/out.json")), r.output, time.time() - t0


def write_summary(out: Path) -> int:
    payloads = [json.loads(p.read_text()) for p in sorted((out / "jobs").glob("*.json"))]
    rows = merge(payloads)
    if rows:
        with open(out / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return len(rows)


def cmd_bench(d, image, bundle, a) -> int:
    print(f"bench: 1 sandbox, {a.cores} cores, {a.gib} GiB, {a.seeds} seeds", flush=True)
    t0 = time.time()
    sb = make_sandbox(d, image, bundle, a, lifetime_s=900)
    try:
        print(f"sandbox ready in {time.time() - t0:.0f}s", flush=True)
        # Two batches of the hardest cell: the second shows what the compile cache saves.
        for b in (0, 1):
            job = {"margin": 1500, "threats": 16, "red": 0.6, "base_seed": FIRST_SEED + b * a.seeds}
            _, log, wall = run_job(sb, job, a, timeout_s=600)
            peak = [ln for ln in log.splitlines() if ln.startswith("PEAK_RSS_MIB")]
            print(f"batch {b}: {wall:.0f}s {peak[-1] if peak else ''}\n{log[-700:]}", flush=True)
    finally:
        d.delete(sb)
        print("sandbox deleted", flush=True)
    return 0


def cmd_run(d, image, bundle, a) -> int:
    cost = usd_per_hour(a.sandboxes, a.cores, a.gib) * (a.minutes + 3) / 60
    if cost > a.max_usd:
        sys.exit(f"worst case ${cost:.2f} is over --max-usd {a.max_usd}")
    commit = git("rev-parse", "HEAD").decode().strip()
    out = a.out or REPO / "runs" / "daytona" / time.strftime("%Y%m%d-%H%M%S")
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    jobs: queue.Queue = queue.Queue()
    for job in build_jobs(a.batches, a.seeds):
        jobs.put(job)
    total = jobs.qsize()
    deadline = time.time() + a.minutes * 60
    lock = threading.Lock()
    walls: list[float] = []
    errors: list[str] = []
    live = [0]
    print(f"{a.sandboxes} sandboxes x {a.cores} cores ({a.sandboxes * a.cores * 2} vCPU), {a.gib} GiB; "
          f"{total} jobs; stop in {a.minutes} min; worst case ${cost:.2f}; code {commit[:7]} -> {out}", flush=True)

    def worker(i: int) -> None:
        try:
            sb = make_sandbox(d, image, bundle, a, lifetime_s=int((a.minutes + 3) * 60))
        except Exception as e:  # noqa: BLE001 - quota or capacity: run with fewer
            with lock:
                errors.append(f"sandbox {i}: {type(e).__name__}: {e}"[:400])
            return
        with lock:
            live[0] += 1
        try:
            failures = 0
            while failures < 3:
                left = deadline - time.time()
                with lock:
                    expected = statistics.median(walls) if walls else 0
                if left < max(30, expected):
                    break
                try:
                    job = jobs.get_nowait()
                except queue.Empty:
                    break
                try:
                    payload, _, wall = run_job(sb, job, a, timeout_s=left)
                except Exception as e:  # noqa: BLE001
                    failures += 1
                    with lock:
                        errors.append(f"job {job}: {type(e).__name__}: {e}"[:1800])
                    if not job.get("retried"):
                        jobs.put({**job, "retried": True})
                    continue
                failures = 0
                payload["daytona"] = {"git_commit": commit, "job": job, "wall_s": round(wall, 1)}
                name = f"b{job['batch']:02d}_m{job['margin']}_t{job['threats']}_r{job['red']}.json"
                (out / "jobs" / name).write_text(json.dumps(payload, sort_keys=True))
                with lock:
                    walls.append(wall)
        finally:
            try:
                d.delete(sb)
            except Exception as e:  # noqa: BLE001 - the lifecycle timeout still deletes it
                with lock:
                    errors.append(f"delete sandbox {i}: {e}"[:400])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(a.sandboxes)]
    for t in threads:
        t.start()
    last = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        if time.time() - last > 60:
            last = time.time()
            with lock:
                print(f"{time.strftime('%H:%M:%S')} sandboxes={live[0]} done={len(walls)}/{total} "
                      f"errors={len(errors)}", flush=True)
    (out / "errors.log").write_text("\n".join(errors))
    rows = write_summary(out)
    print(f"done={len(walls)}/{total} sandboxes_started={live[0]} errors={len(errors)} summary_rows={rows} "
          f"median_job_s={statistics.median(walls) if walls else 0:.0f}\n{out}", flush=True)
    for e in errors[:5]:
        print("  ", e[-600:])
    return 0 if walls else 1


def cmd_cleanup(d) -> int:
    n = 0
    for sb in d.search_iter(labels=LABELS):
        try:
            d.delete(sb.id)
            n += 1
        except Exception as e:  # noqa: BLE001
            print(f"{sb.id}: {e}")
    print(f"deleted {n} sandboxes labelled {LABELS}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("bench", "run", "cleanup", "merge"))
    ap.add_argument("--sandboxes", type=int, default=5)
    ap.add_argument("--cores", type=int, default=2, help="Daytona cores per sandbox (1 core = 2 vCPUs)")
    ap.add_argument("--gib", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=16, help="seeds per job")
    ap.add_argument("--batches", type=int, default=50, help="upper bound on seed batches per cell")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--max-usd", type=float, default=25.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.command == "merge":
        print(f"{write_summary(a.out)} rows -> {a.out / 'summary.csv'}")
        return 0
    d = client()
    if a.command == "cleanup":
        return cmd_cleanup(d)
    bundle = git("archive", "--format=tar.gz", "HEAD", "--", *BUNDLE_PATHS)
    print(f"bundle {len(bundle) / 1e6:.1f} MB from HEAD", flush=True)
    image = ensure_image(d)
    return (cmd_bench if a.command == "bench" else cmd_run)(d, image, bundle, a)


if __name__ == "__main__":
    raise SystemExit(main())
