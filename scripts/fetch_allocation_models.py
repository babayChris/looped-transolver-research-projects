"""Download pinned safetensors, reviewed model sources and tokenizers into runs/, without executing them."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import time

DEST = Path(__file__).resolve().parents[1]/"runs/compute-allocation"
REVISIONS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c")
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(task):
    name, repo, rev, file = task
    path = DEST/name/file['rfilename']
    expected = file.get('lfs', {}).get('sha256')
    part = path.with_suffix(path.suffix+'.partial')
    if not path.exists():
        start = time.monotonic()
        print("Fetching", name, path.name, flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{path.name}"
        if not part.exists() or part.stat().st_size < file['size']:
            subprocess.run(["curl", "-fsSL", "--connect-timeout", "25", "--speed-limit", "1024",
                            "--speed-time", "90", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
        if part.stat().st_size != file['size'] or (expected and sha(part) != expected):
            raise ValueError(f"Bad download: {path}")
        part.replace(path)
        print("Done", name, path.name, round(time.monotonic()-start,1), "s", flush=True)
    if path.stat().st_size != file['size']:
        raise ValueError(path)
    digest = sha(path)
    if expected and digest != expected:
        raise ValueError(path)
    return (str(path.relative_to(DEST)), digest)


def main():
    tasks = []
    for name, (repo, rev) in REVISIONS.items():
        (DEST/name).mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
        assert meta['sha'] == rev
        for f in meta['siblings']:
            fn = f['rfilename']
            if '/' not in fn and fn.endswith(('.py','.json','.txt','.safetensors','.md')):
                tasks.append((name,repo,rev,f))
    files = {}
    for weights, workers in [(False,6),(True,2)]:
        with ThreadPoolExecutor(workers) as pool:
            files.update(pool.map(fetch,[t for t in tasks if t[-1]['rfilename'].endswith('safetensors') == weights]))
        (DEST/('models.json' if weights else 'sources.json')).write_text(json.dumps(
            dict(revisions=REVISIONS, sha256=files),indent=2)+'\n')
if __name__ == '__main__':
    main()
