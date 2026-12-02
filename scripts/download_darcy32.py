"""Fetch the official NeuralOperator Darcy32 archive and verify its published checksum."""

import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/neuraloperator"
URL = "https://zenodo.org/records/12784353/files/darcy_32.tgz"
MD5 = "24c0033f0c0b75f3df546073111ae154"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / "darcy_32.tgz"
    if not archive.exists():
        partial = archive.with_suffix(".tgz.partial")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != MD5:
        raise ValueError("Archive differs from the checksum published by Zenodo; refusing extraction")
    allowed = {"darcy_train_32.pt", "darcy_test_32.pt"}
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if {member.name for member in members} != allowed:
            raise ValueError("Unexpected archive entries")
        for member in members:
            if not member.isfile() or member.size > 512 * 1024 * 1024:
                raise ValueError("Unsupported archive member")
            path = DEST / member.name
            if path.exists():
                continue
            with tar.extractfile(member) as source, path.open("xb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
    metadata = {"creators": "NeuralOperator Team", "title": "Darcy Flow Dataset",
                "doi": "10.5281/zenodo.12784353", "version": "v2", "url": URL,
                "license": "CC BY 4.0", "archive_md5": md5.hexdigest(),
                "archive_sha256": sha.hexdigest(),
                "note": "Official archive extracted unchanged; no tensor test data inspected"}
    (DEST / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
