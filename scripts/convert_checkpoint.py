#!/usr/bin/env python
"""One-way converter: a pre-schema-4 pickle checkpoint -> a schema-4 Orbax directory.

    uv run python scripts/convert_checkpoint.py --trusted-pickle checkpoints/theatre_1000.pkl checkpoints/theatre_1000

`naigos/rl/checkpoint.py` stopped reading pickle entirely (next-steps.md G-3):
`pickle.load` runs arbitrary code to reconstruct whatever the bytes claim to
be, which makes a checkpoint from an untrusted source a code-execution vector.
Only convert a file whose origin and integrity you have verified.
The converter writes only Orbax checkpoints.

The blob's *shape* does not change, only how it is written to disk, so this is
a direct pickle.load -> orbax.save, with the schema field bumped to 4. A
pre-resume (schema 1) checkpoint converts too; it simply has no `recovery`
block, exactly as it did not before, and `naigos.rl.checkpoint.is_resumable`
still refuses it on that ground.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from naigos.rl import checkpoint  # noqa: E402


def convert(src: Path, dst: Path, *, force: bool = False) -> None:
    if dst.is_symlink() or (hasattr(dst, 'is_junction') and dst.is_junction()):
        raise SystemExit(f'{dst}: refusing a linked destination')
    src, dst = src.resolve(), dst.resolve()
    if not src.is_file():
        raise SystemExit(f'{src}: expected a trusted legacy checkpoint file')
    if src == dst or dst in src.parents:
        raise SystemExit('The destination must be separate from the source checkpoint')
    if dst.exists():
        if not force:
            raise SystemExit(f'{dst} already exists; pass --force to overwrite')
        if not checkpoint._is_valid_checkpoint_dir(dst):
            raise SystemExit(f'{dst}: refusing to replace a non-checkpoint path')

    with src.open('rb') as f:
        blob = pickle.load(f)
    if not isinstance(blob, dict) or 'actor' not in blob:
        raise SystemExit(f'{src} does not look like a Naigos checkpoint (no top-level actor)')

    old_schema = blob.get('schema')
    if old_schema not in (None, 1, 2, 3):
        raise SystemExit(f'{src}: expected a pre-schema-4 checkpoint')
    blob['schema'] = 4
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as staging:
        converted = Path(staging) / 'converted'
        checkpoint.save_pytree(converted, blob)
        checkpoint.load(converted)
        if not dst.exists():
            converted.rename(dst)
        else:
            if not force or dst.is_symlink() or not checkpoint._is_valid_checkpoint_dir(dst):
                raise SystemExit(f'{dst}: refusing to overwrite the destination')
            backup_dir = Path(tempfile.mkdtemp(dir=dst.parent, prefix='checkpoint-backup-'))
            backup = backup_dir / 'previous'
            dst.rename(backup)
            try:
                converted.rename(dst)
            except BaseException:
                backup.rename(dst)
                backup_dir.rmdir()
                raise
            shutil.rmtree(backup_dir)
    print(f'{src} (schema {old_schema}) -> {dst} (schema 4)')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path, help="the old .pkl checkpoint")
    ap.add_argument("dst", type=Path, help="the new checkpoint directory to write")
    ap.add_argument("--force", action="store_true", help="overwrite dst if it already exists")
    ap.add_argument('--trusted-pickle', action='store_true',
                    help='confirm that the input is trusted because pickle can execute code')
    a = ap.parse_args(argv)
    if not a.trusted_pickle:
        ap.error('Only convert verified, trusted inputs. Pass --trusted-pickle to confirm.')
    convert(a.src, a.dst, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
