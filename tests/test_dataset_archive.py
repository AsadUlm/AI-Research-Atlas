"""Tests for the dataset archive. Synthetic files only; no network."""

from __future__ import annotations

import json
import zipfile

from src.shared import dataset_archive as da


def make_zip(path, files, index_files=None):
    index = {"files": index_files or {}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(da.INDEX_NAME, json.dumps(index))
        for name, data in files.items():
            z.writestr(name, data)


def entry(data: bytes):
    import hashlib

    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_install_writes_verified_files(tmp_path):
    data = b"a,b\n1,2\n"
    archive = tmp_path / "x.zip"
    make_zip(archive, {"data/processed/t.csv": data}, {"data/processed/t.csv": entry(data)})
    dest = tmp_path / "repo"
    assert da.install(archive, dest) == []
    assert (dest / "data/processed/t.csv").read_bytes() == data


def test_corrupt_file_blocks_every_write(tmp_path):
    good, bad = b"ok", b"changed"
    archive = tmp_path / "x.zip"
    make_zip(
        archive,
        {"a.csv": good, "b.csv": bad},
        {"a.csv": entry(good), "b.csv": entry(b"original")},
    )
    dest = tmp_path / "repo"
    assert da.install(archive, dest) == ["b.csv: hash differs"]
    assert not dest.exists()


def test_missing_member_is_reported(tmp_path):
    archive = tmp_path / "x.zip"
    make_zip(archive, {}, {"a.csv": entry(b"x")})
    assert da.install(archive, tmp_path / "repo") == ["a.csv: missing from archive"]


def test_unsafe_path_is_rejected(tmp_path):
    archive = tmp_path / "x.zip"
    make_zip(archive, {"../evil.csv": b"x"}, {"../evil.csv": entry(b"x")})
    assert da.install(archive, tmp_path / "repo") == ["../evil.csv: unsafe path"]
    assert not (tmp_path / "evil.csv").exists()


def test_members_are_relative_sorted_and_exclude_raw_records():
    members = [p.as_posix() for p in da.archive_members()]
    assert members == sorted(members)
    assert "data/processed/papers.csv" in members
    assert "docs/data_dictionary.md" in members
    assert not any(m.endswith(".jsonl") or "cache" in m for m in members)
    assert not any(m.startswith("/") or ".env" in m for m in members)


def test_zip_bytes_are_deterministic(tmp_path):
    def write(path):
        with zipfile.ZipFile(path, "w") as z:
            da._add(z, "a.txt", b"same")

    write(tmp_path / "1.zip")
    write(tmp_path / "2.zip")
    assert (tmp_path / "1.zip").read_bytes() == (tmp_path / "2.zip").read_bytes()
