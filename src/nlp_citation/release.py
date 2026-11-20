"""Build or install a hash-verified, complete NLP citation ZIP."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from src.shared.preprocessing import file_sha256

from .collect import ROOT, VERSION
from .dataset import MANIFEST, MEMBERS, PROCESSED, verify

ARCHIVE = f"{VERSION}.zip"
ARCHIVE_MEMBERS = MEMBERS | {MANIFEST}
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def unpack(archive: Path, destination: Path, expected_sha256: str) -> dict:
    if destination.exists():
        raise FileExistsError(f"Dataset destination already exists: {destination}")
    if file_sha256(archive) != expected_sha256.lower():
        raise ValueError("ZIP SHA-256 does not match the release companion")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".nlp-install-"
    ) as scratch:
        unpacked = Path(scratch) / VERSION
        unpacked.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            expected = {f"{VERSION}/{name}" for name in ARCHIVE_MEMBERS}
            if set(bundle.namelist()) != expected or len(bundle.namelist()) != len(
                expected
            ):
                raise ValueError("Unexpected ZIP layout or repeated members")
            for name in sorted(ARCHIVE_MEMBERS):
                with (
                    bundle.open(f"{VERSION}/{name}") as source,
                    (unpacked / name).open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
        manifest = verify(unpacked, require_complete=True)
        unpacked.rename(destination)
    return manifest


def build(directory: Path, dist: Path) -> tuple[Path, Path]:
    verify(directory, require_complete=True)
    dist.mkdir(parents=True, exist_ok=True)
    target, companion = dist / ARCHIVE, dist / f"{ARCHIVE}.sha256"
    if target.exists() or companion.exists():
        raise FileExistsError("A versioned archive or checksum already exists")
    with tempfile.TemporaryDirectory(dir=dist, prefix=".nlp-release-") as scratch:
        work = Path(scratch)
        archive = work / ARCHIVE
        with zipfile.ZipFile(archive, "w", allowZip64=True) as bundle:
            for name in sorted(ARCHIVE_MEMBERS):
                entry = zipfile.ZipInfo(f"{VERSION}/{name}", FIXED_TIME)
                entry.compress_type = (
                    zipfile.ZIP_STORED if name.endswith(".gz") else zipfile.ZIP_DEFLATED
                )
                entry.external_attr = 0o644 << 16
                with (
                    (directory / name).open("rb") as source,
                    bundle.open(entry, "w", force_zip64=True) as out,
                ):
                    shutil.copyfileobj(source, out)
        sha = file_sha256(archive)
        unpack(archive, work / "verified", sha)
        checksum = work / companion.name
        checksum.write_text(f"{sha}  {ARCHIVE}\n", encoding="ascii", newline="\n")
        archive.rename(target)
        checksum.rename(companion)
    return target, companion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    create = sub.add_parser("build")
    create.add_argument("--directory", type=Path, default=PROCESSED / VERSION)
    create.add_argument("--dist", type=Path, default=ROOT / "dist")
    install = sub.add_parser("install")
    install.add_argument("archive", type=Path)
    install.add_argument("--checksum", type=Path)
    install.add_argument("--destination", type=Path, default=PROCESSED / VERSION)
    args = parser.parse_args()
    if args.mode == "build":
        archive, checksum = build(args.directory, args.dist)
        print(
            f"{archive} ({archive.stat().st_size} bytes)\n{checksum.read_text(encoding='ascii').strip()}"
        )
    else:
        sidecar = args.checksum or args.archive.with_name(f"{args.archive.name}.sha256")
        fields = sidecar.read_text(encoding="ascii").split()
        if len(fields) != 2 or fields[1] != ARCHIVE:
            raise ValueError("Malformed or mismatched release checksum companion")
        manifest = unpack(args.archive, args.destination, fields[0])
        print(
            f"Verified {manifest['version']} ({len(manifest['files'])} files) at {args.destination}"
        )


if __name__ == "__main__":
    main()
