"""Reassemble checkpoint files that were split into <25 MB shards for GitHub.

Every ``<file>.partNN`` group under ``checkpoints/`` is concatenated in order back into ``<file>``,
and the result is verified against the SHA-256 recorded in ``checkpoints/MANIFEST.csv``.

Usage (from anywhere)::

    python checkpoints/reassemble.py            # reassemble and verify, keep the shards
    python checkpoints/reassemble.py --delete   # also delete the shards after a successful check
"""

import argparse
import csv
import hashlib
import logging
import sys
from collections import defaultdict
from pathlib import Path

CHECKPOINTS_DIR = Path(__file__).resolve().parent
MANIFEST = CHECKPOINTS_DIR / "MANIFEST.csv"
SHARD_MARKER = ".part"
CHUNK_BYTES = 1 << 20

logger = logging.getLogger(__name__)


def _expected_hashes() -> dict[str, str]:
    with MANIFEST.open(newline="") as f:
        return {row["file"]: row["sha256"] for row in csv.DictReader(f)}


def _shard_groups() -> dict[Path, list[Path]]:
    groups: dict[Path, list[Path]] = defaultdict(list)
    for shard in CHECKPOINTS_DIR.rglob(f"*{SHARD_MARKER}*"):
        stem, _, index = shard.name.rpartition(SHARD_MARKER)
        if index.isdigit():
            groups[shard.with_name(stem)].append(shard)
    return {target: sorted(shards) for target, shards in groups.items()}


def _join(target: Path, shards: list[Path]) -> str:
    digest = hashlib.sha256()
    with target.open("wb") as out:
        for shard in shards:
            with shard.open("rb") as src:
                while chunk := src.read(CHUNK_BYTES):
                    out.write(chunk)
                    digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Reassemble all shard groups; return a non-zero exit code if any checksum fails."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delete", action="store_true", help="delete the shards after a successful check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    expected = _expected_hashes()
    groups = _shard_groups()
    if not groups:
        logger.info("No shards found; nothing to do.")
        return 0

    failures = 0
    for target, shards in sorted(groups.items()):
        rel = target.relative_to(CHECKPOINTS_DIR).as_posix()
        sha = _join(target, shards)
        if sha != expected.get(rel):
            logger.error("FAIL  %s (sha256 %s does not match MANIFEST.csv)", rel, sha)
            failures += 1
            continue
        logger.info("OK    %s (%d shards)", rel, len(shards))
        if args.delete:
            for shard in shards:
                shard.unlink()

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
