"""Stage the Transolver++ standard benchmarks and a DrivAerNet++ sample onto cluster storage.

Sources are the ones the thuml/Transolver README links: the Geo-FNO and FNO Google Drive folders.
NS2d comes from the FNO zip; Darcy from the FNO Darcy_421.zip (an HF mirror exists, but its
"smooth2" test file is a byte copy of smooth1, so it is not used). Drive publishes no checksums:
every file is checked against the byte size measured on 2026-12-05, zip members are checked against
their stored CRC32, array headers are checked against the shapes the Transolver loaders expect, and
the SHA-256 of what landed is recorded in a manifest beside the data and in OUTPUT_DIR.

DrivAerNet++ (CC BY-NC 4.0) is staged as a sample only, from the processed HF mirror
ayz2/drivaernet_processed; the official Dataverse copy needs a guestbook form per download.
"""

import argparse
import hashlib
import html
import json
import os
import re
from pathlib import Path
import time
import zipfile

import numpy as np
import requests
import scipy.io

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"

# (dataset, relative path, drive id, bytes)
FILES = [
    ("elasticity", "elasticity/Meshes/Random_UnitCell_sigma_10.npy", "1Ia5izgUum-IQLdO6PW70HO8AdAqA_IVb", 15_552_080),
    ("elasticity", "elasticity/Meshes/Random_UnitCell_XY_10.npy", "1I-fO-RsFvD3nqBuFrg67R0yqTFdD_gpA", 31_104_080),
    ("plasticity", "plasticity/plas_N987_T20.mat", "14CPGK_ljae5c6dm2nRraY2kIDt39JX3d", 1_613_335_719),
    ("airfoil", "airfoil/naca/NACA_Cylinder_X.npy", "16EY0obqsccypaDFVY0wlsXX73SlD5TMy", 224_518_448),
    ("airfoil", "airfoil/naca/NACA_Cylinder_Y.npy", "1rJUPtIhTAsG8TQnqV5mljjgQlyz0NJvJ", 224_518_448),
    ("airfoil", "airfoil/naca/NACA_Cylinder_Q.npy", "1AjW0t0YolY680J6xTQJ_g5bqTSJAZDZc", 1_122_591_728),
    ("pipe", "pipe/Pipe_X.npy", "1_FS-9Z1eZ3BmlDvANB7Y4-auwxwNnhnY", 307_525_808),
    ("pipe", "pipe/Pipe_Y.npy", "1ZjB4kEauqViMmz18ZfVaMpiuFhgZtRDX", 307_525_808),
    ("pipe", "pipe/Pipe_Q.npy", "1Yj1EOYwCYBhlURISNHqvE3atVLDS_Jmp", 922_577_168),
    ("ns2d", "ns2d/NavierStokes_V1e-5_N1200_T20.zip", "1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5", 371_863_062),
    ("darcy", "darcy/Darcy_421.zip", "1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf", 3_347_104_748),
]

# Shapes as stored, from the file headers.
NPY = {
    "Random_UnitCell_sigma_10.npy": (972, 2000),
    "Random_UnitCell_XY_10.npy": (972, 2, 2000),
    "NACA_Cylinder_X.npy": (2490, 221, 51),
    "NACA_Cylinder_Y.npy": (2490, 221, 51),
    "NACA_Cylinder_Q.npy": (2490, 5, 221, 51),
    "Pipe_X.npy": (2310, 129, 129),
    "Pipe_Y.npy": (2310, 129, 129),
    "Pipe_Q.npy": (2310, 3, 129, 129),
}
MAT = {
    "plas_N987_T20.mat": {"input": (987, 101), "output": (987, 101, 31, 20, 4)},
    "NavierStokes_V1e-5_N1200_T20.mat": {"u": (1200, 64, 64, 20)},
    "piececonst_r421_N1024_smooth1.mat": {"coeff": (1024, 421, 421), "sol": (1024, 421, 421)},
    "piececonst_r421_N1024_smooth2.mat": {"coeff": (1024, 421, 421), "sol": (1024, 421, 421)},
}
ZIP_MEMBERS = {
    "NavierStokes_V1e-5_N1200_T20.zip": {"NavierStokes_V1e-5_N1200_T20.mat"},
    "Darcy_421.zip": {"piececonst_r421_N1024_smooth1.mat", "piececonst_r421_N1024_smooth2.mat"},
}

DRIVAER_REPO = "ayz2/drivaernet_processed"
DRIVAER_REV = "d6a4975ad7ce025897169b2f0eca466b966b73a3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DriveRefused(Exception):
    pass


def confirm_form(page: str) -> tuple[str, dict] | None:
    """Drive's large-file warning is a GET form; return its action and hidden fields."""
    action = re.search(r'<form[^>]+action="([^"]+)"', page)
    fields = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page))
    return (html.unescape(action.group(1)), fields) if action and "id" in fields else None


def fetch(file_id: str, target: Path, size: int) -> None:
    """Download from Drive with byte-range resume; give up after 6 failed attempts."""
    if target.exists() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".partial")
    session = requests.Session()
    url, params = DRIVE.format(file_id), None
    page = ""
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with session.get(url, params=params, headers=headers, stream=True, timeout=60) as r:
                if r.headers.get("content-type", "").startswith("text/html"):
                    page = r.text
                    form = confirm_form(page)
                    if form and params is None:
                        url, params = form
                        print(f"  following Drive confirm form for {target.name}", flush=True)
                        continue
                    raise RuntimeError(f"Drive returned HTML for {target.name}")
                if have and r.status_code != 206:
                    have = 0
                r.raise_for_status()
                with part.open("ab" if have else "wb") as out:
                    for chunk in r.iter_content(8 * 1024 * 1024):
                        out.write(chunk)
        except (requests.RequestException, RuntimeError) as err:
            print(f"  retry {attempt + 1} for {target.name}: {err}", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if part.stat().st_size == size:
            part.rename(target)
            return
        print(f"  short read for {target.name}: {part.stat().st_size}/{size}", flush=True)
    if page and (out := os.environ.get("OUTPUT_DIR")):
        Path(out, f"drive_refusal_{target.name}.html").write_text(page[:20000])
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    raise DriveRefused(f"{target.name}: {html.unescape(title.group(1)).strip() if title else 'no data after retries'}")


def check_npy(path: Path) -> dict:
    arr = np.load(path, mmap_mode="r")
    want = NPY[path.name]
    if arr.shape != want:
        raise SystemExit(f"{path.name}: shape {arr.shape}, expected {want}")
    return {"shape": list(arr.shape), "dtype": str(arr.dtype)}


def check_mat(path: Path) -> dict:
    found = {name: shape for name, shape, _ in scipy.io.whosmat(path)}
    for key, want in MAT[path.name].items():
        if tuple(found.get(key, ())) != want:
            raise SystemExit(f"{path.name}: {key} is {found.get(key)}, expected {want}")
    return {"variables": {k: list(v) for k, v in found.items()}}


def unzip(path: Path) -> list[Path]:
    """Extract the expected members; zipfile raises BadZipFile if a CRC32 does not match."""
    out = []
    with zipfile.ZipFile(path) as zf:
        members = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
        wanted = ZIP_MEMBERS[path.name]
        if not wanted <= set(members):
            raise SystemExit(f"{path.name}: members {sorted(members)}, expected {sorted(wanted)}")
        for name in sorted(wanted):
            info, target = members[name], path.parent / name
            if not (target.exists() and target.stat().st_size == info.file_size):
                with zf.open(info) as src, target.open("wb") as dst:
                    while chunk := src.read(16 * 1024 * 1024):
                        dst.write(chunk)
            out.append(target)
    return out


# When Drive refuses a zip, take its members from HF mirrors whose byte size matches the zip member.
# The Darcy mirror's smooth2 is a copy of its smooth1, so only smooth1 is taken from it.
HF_FALLBACK = {
    "NavierStokes_V1e-5_N1200_T20.zip": [
        ("sogeeking/navier-stokes-1e-5", "NavierStokes_V1e-5_N1200_T20.mat", 412_877_192)],
    "Darcy_421.zip": [
        ("LDA1020/muTransfer-FNO-data", "darcy/piececonst_r421_N1024_smooth1.mat", 1_692_307_453)],
}


def hf_fallback(zip_target: Path) -> tuple[dict, list[str]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    record = {"source": "huggingface mirror", "checked": {}}
    for repo, path, size in HF_FALLBACK[zip_target.name]:
        rev = api.dataset_info(repo).sha
        info = api.get_paths_info(repo, [path], repo_type="dataset", revision=rev, expand=True)[0]
        name = Path(path).name
        target = zip_target.parent / name
        if not (target.exists() and target.stat().st_size == size):
            got = Path(hf_hub_download(repo, path, repo_type="dataset", revision=rev, local_dir=zip_target.parent / ".hf"))
            got.rename(target)
        digest = sha256(target)
        if target.stat().st_size != size or info.size != size or digest != info.lfs.sha256:
            raise SystemExit(f"{repo}/{path}: size or checksum differs from the original")
        record["checked"][name] = {**check_mat(target), "repo": repo, "revision": rev,
                                   "bytes": size, "sha256": digest}
    missing = sorted(ZIP_MEMBERS[zip_target.name] - set(record["checked"]))
    return record, missing


def stage_drivaer(dest: Path, n: int) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    kw = dict(repo_type="dataset", revision=DRIVAER_REV)
    meta = ["README.md", "RELEASE.json", "collated/manifest.json", "collated/norm_stats.npz"]
    meta += [e.path for e in api.list_repo_tree(DRIVAER_REPO, path_in_repo="collated/splits", **kw)
             if getattr(e, "size", None) is not None]
    paths = sorted(e.path for e in api.list_repo_tree(DRIVAER_REPO, path_in_repo="collated/samples", **kw)
                   if e.path.endswith(".npy"))[:n]
    samples = api.get_paths_info(DRIVAER_REPO, paths, expand=True, **kw)
    record = {"source": f"https://huggingface.co/datasets/{DRIVAER_REPO}", "revision": DRIVAER_REV,
              "license": "CC BY-NC 4.0 (non-commercial)", "files": {}}
    for p in meta:
        hf_hub_download(DRIVAER_REPO, p, local_dir=dest, **kw)
        record["files"][p] = {"bytes": (dest / p).stat().st_size}
    for e in samples:
        target = Path(hf_hub_download(DRIVAER_REPO, e.path, local_dir=dest, **kw))
        if target.stat().st_size != e.size or sha256(target) != e.lfs.sha256:
            raise SystemExit(f"checksum mismatch: {e.path}")
        arr = np.load(target, mmap_mode="r")
        if arr.ndim != 2 or arr.shape[1] != 7:
            raise SystemExit(f"{e.path}: shape {arr.shape}, expected (points, 7)")
        record["files"][e.path] = {"bytes": e.size, "sha256": e.lfs.sha256, "shape": list(arr.shape)}
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--only", nargs="*", help="subset of datasets to stage")
    parser.add_argument("--drivaer-samples", type=int, default=8)
    args = parser.parse_args()

    old = args.dest / "manifest.json"
    manifest = json.loads(old.read_text()) if old.exists() else {"datasets": {}}
    manifest["staged"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    failed: list[str] = []
    for name, rel, file_id, size in FILES:
        if args.only and name not in args.only:
            continue
        target = args.dest / rel
        t0 = time.time()
        try:
            fetch(file_id, target, size)
        except DriveRefused as err:
            print(f"FAILED {err}", flush=True)
            if target.name in HF_FALLBACK:
                record, missing = hf_fallback(target)
                manifest["datasets"].setdefault(name, {})[rel] = record
                failed.extend(f"{m}: only on Google Drive, which refused it" for m in missing)
                print(f"{rel}: HF mirror gave {sorted(record['checked'])} in {time.time() - t0:.0f}s", flush=True)
            else:
                failed.append(str(err))
            continue
        record = {"drive_id": file_id, "bytes": size, "sha256": sha256(target)}
        checks = unzip(target) if target.suffix == ".zip" else [target]
        record["checked"] = {}
        for path in checks:
            info = check_npy(path) if path.suffix == ".npy" else check_mat(path)
            if path != target:
                info.update(bytes=path.stat().st_size, sha256=sha256(path))
            record["checked"][path.name] = info
        manifest["datasets"].setdefault(name, {})[rel] = record
        print(f"{rel}: {size / 1e9:.2f} GB ok in {time.time() - t0:.0f}s", flush=True)

    if not args.only or "drivaernetpp" in args.only:
        t0 = time.time()
        manifest["datasets"]["drivaernetpp"] = stage_drivaer(args.dest / "drivaernetpp_sample", args.drivaer_samples)
        print(f"drivaernetpp sample: {args.drivaer_samples} cases ok in {time.time() - t0:.0f}s", flush=True)

    manifest["failed"] = failed
    text = json.dumps(manifest, indent=2)
    (args.dest / "manifest.json").write_text(text)
    if out := os.environ.get("OUTPUT_DIR"):
        Path(out, "stage_manifest.json").write_text(text)
    print(json.dumps({k: len(v.get("files", v)) for k, v in manifest["datasets"].items()}), flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} file(s) not staged: " + "; ".join(failed))


if __name__ == "__main__":
    main()
