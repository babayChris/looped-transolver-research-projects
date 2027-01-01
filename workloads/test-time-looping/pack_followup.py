"""Make an isolated snapshot for one follow-up, without modifying the older LT1 snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def pack(name, path):
    path.mkdir(parents=True, exist_ok=False)
    def add(src, dest=None):
        target = path / (dest or src.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    for f in ("pyproject.toml", "uv.lock", "run_followup.sh", f"{name}.yaml"):
        add(HERE / f)
    for f in ("protocol.md", "followups.md"):
        add(ROOT / "docs/test-time-looping" / f, "protocol/" + f)
    for f in ("__init__", "baselines", "benchmarks", "contrast", "data", "looping", "lt0", "lt1",
              "lt_analysis", "model", "fresh_darcy", name):
        add(ROOT / "looped_transolver" / f"{f}.py", f"looped_transolver/{f}.py")
    for f in ("lt1", name):
        add(ROOT / "configs" / f"{f}.json", f"configs/{f}.json")
    if name == "conditioning":
        for s in range(3):
            ckpt = f"LRI_seed{s}.pt"
            add(ROOT / "runs/lt1-cluster-14f85589ea/checkpoints" / ckpt, "baseline/" + ckpt)
        for f in ("test_c4_g33.npz", "test_c32_g33.npz", "manifest.json"):
            add(ROOT / "data/darcy-fresh-20261225" / f, "fresh/" + f)
    manifest = {"git_base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sha256": {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(path.rglob("*")) if p.is_file()}}
    (path / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("lt7", "conditioning"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    pack(args.name, args.path)
