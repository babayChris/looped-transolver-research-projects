"""Stage the Transolver++ AirCraft dataset from Hugging Face onto cluster storage and verify it.

Source: GeoPT/Downstream_Physics_Simulation, AirCraft/, pinned to one commit. Every file is checked
against the SHA-256 the Hub publishes for it, and every field file is opened to confirm the schema
the Transolver++ loader expects. A manifest goes beside the data and into OUTPUT_DIR, so the
job record keeps the proof without storing the 7 GB itself.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
from huggingface_hub import HfApi, hf_hub_download

REPO = "GeoPT/Downstream_Physics_Simulation"
REVISION = "01d8d735affe62ee111f449bab98a8bace5d0703"
PREFIX = "AirCraft/"
EXPECTED_CASES = 150


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_case(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        n = f["pos"].shape[0]
        assert f["pos"].shape == (n, 3), path
        assert f["normals"].shape == (n, 3), path
        assert f["values"].shape == (n, 6), path
        attrs = {k: float(f.attrs[k]) for k in ("Ma", "alpha", "beta")}
    return {"points": int(n), **attrs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--fields-only", action="store_true", help="skip the *_edge.h5 files")
    args = parser.parse_args()

    entries = [
        e for e in HfApi().list_repo_tree(
            REPO, path_in_repo=PREFIX.rstrip("/"), repo_type="dataset",
            revision=REVISION, expand=True,
        )
        if e.path.endswith(".h5") and not (args.fields_only and e.path.endswith("_edge.h5"))
    ]
    fields = [e for e in entries if not e.path.endswith("_edge.h5")]
    if len(fields) != EXPECTED_CASES:
        raise SystemExit(f"expected {EXPECTED_CASES} cases at {REVISION}, found {len(fields)}")
    print(f"{len(entries)} files, {sum(e.size for e in entries) / 1e9:.2f} GB -> {args.dest}", flush=True)

    args.dest.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "revision": REVISION,
        "license": "MIT (per dataset card)",
        "origin": "Transolver++ AirCraft (Luo et al., ICML 2025), redistributed by GeoPT",
        "channels_inferred": ["Cp", "rho", "u", "v", "w", "p"],
        "files": {},
    }
    start = time.time()
    for i, entry in enumerate(sorted(entries, key=lambda e: e.path), 1):
        name = entry.path.removeprefix(PREFIX)
        expected = entry.lfs.sha256
        # local_dir writes straight to dest/AirCraft/<name>, bypassing the shared HF cache.
        target = Path(hf_hub_download(
            REPO, entry.path, repo_type="dataset", revision=REVISION, local_dir=args.dest,
        ))
        if target.stat().st_size != entry.size or sha256(target) != expected:
            target.unlink()
            raise SystemExit(f"checksum mismatch: {name}")
        record = {"bytes": entry.size, "sha256": expected}
        if not name.endswith("_edge.h5"):
            record.update(check_case(target))
        manifest["files"][name] = record
        if i % 20 == 0 or i == len(entries):
            print(f"[{i}/{len(entries)}] {time.time() - start:.0f}s", flush=True)

    points = [r["points"] for r in manifest["files"].values() if "points" in r]
    manifest["summary"] = {
        "cases": len(points), "files": len(entries),
        "bytes": sum(e.size for e in entries),
        "points_min": min(points), "points_max": max(points),
    }
    text = json.dumps(manifest, indent=2)
    (args.dest / PREFIX / "manifest.json").write_text(text)
    out = os.environ.get("OUTPUT_DIR")
    if out:
        Path(out, "manifest.json").write_text(text)
    print(json.dumps(manifest["summary"]), flush=True)


if __name__ == "__main__":
    main()
