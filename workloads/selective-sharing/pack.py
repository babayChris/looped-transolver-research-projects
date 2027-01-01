"""Assemble three selective-sharing cluster jobs without datasets, weights or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIRECT = HERE.parent / "direct-sharing"
FILES = [
    "looped_transolver/__init__.py", "looped_transolver/direct_sharing.py",
    "looped_transolver/selective.py",
    "third_party/Transolver_plus/Transolver_plus.py", "third_party/Transolver_plus/train_airplane.py",
    "third_party/Transolver_plus/LICENSE", "configs/direct_sharing.json", "configs/selective.json",
    "scripts/train_direct_sharing.py", "scripts/train_selective.py",
    "output/test-time-looping/sharing/layers/ablation.csv",
]


def pack(dest):
    sources = {file: ROOT / file for file in FILES}
    sources.update({file: DIRECT / file for file in ("pyproject.toml", "uv.lock")})
    sources.update({file: HERE / file for file in ("run.sh", "manifest.py")})
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    dest.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest / name)
    for seed in range(3):
        (dest / f"seed{seed}.yaml").write_text(f"""name: transolver-selective-elas-s{seed}
command: bash run.sh {seed}
backend: slurm
tags: [test-time-looping, selective-sharing, elasticity]
resources:
  nodes: 1
  gpus_per_node: 1
  time_limit_minutes: 240
environment:
  project: "."
""")
    files = {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(dest.rglob("*")) if p.is_file()}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (dest / "source_manifest.json").write_text(json.dumps(
        {"git_base": revision, "sha256": files}, indent=2) + "\n")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output", type=Path, default=ROOT / "runs/selective/bundle")
    pack(arg.parse_args().output)
