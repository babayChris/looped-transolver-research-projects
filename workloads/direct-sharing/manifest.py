"""Verify the allowlisted training input and fingerprint the output files."""
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    path = Path("source_manifest.json")
    for name, checksum in json.loads(path.read_text())["sha256"].items():
        if sha(Path(name)) != checksum:
            raise RuntimeError(f"Source checksum mismatch: {name}")
    return sha(path)[:16]


def finish(dest):
    verify()
    required = ["design.json", "source_manifest.json", "errors.npz"]
    seed = json.loads((dest / "design.json").read_text())["actual_worker_seed"]
    for unique in [8, 4, 2, 1]:
        key = f"k{unique}_s{seed}"
        required += [key+".json", key+".log", "final/"+key+".pt"]
    files = {name:sha(dest/name) for name in required}
    (dest / "results_sha256.json").write_text(json.dumps(files, indent=2)+"\n")
    print("Finished verified artifacts", files["errors.npz"])


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        print(verify())
    elif sys.argv[1] == "finish":
        finish(Path(sys.argv[2]))
    else:
        raise ValueError("Unknown operation")
