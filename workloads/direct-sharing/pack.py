"""Assemble an allowlisted cluster snapshot without data or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = [
    "looped_transolver/__init__.py", "looped_transolver/direct_sharing.py",
    "third_party/Transolver_plus/Transolver_plus.py", "third_party/Transolver_plus/train_airplane.py",
    "third_party/Transolver_plus/LICENSE", "configs/direct_sharing.json",
    "scripts/train_direct_sharing.py",
]


def pack(dest):
    dest.mkdir(parents=True, exist_ok=False)
    for file in FILES:
        (dest/file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/file, dest/file)
    for file in ("pyproject.toml", "uv.lock", "run.sh", "manifest.py"):
        shutil.copyfile(HERE/file, dest/file)
    for seed in range(3):
        (dest/f"seed{seed}.yaml").write_text(f"""name: transolver-sharing-elas-s{seed}
command: bash run.sh {seed}
backend: slurm
tags: [test-time-looping, sharing, elasticity]
resources:
  nodes: 1
  gpus_per_node: 1
  time_limit_minutes: 240
environment:
  project: "."
""")
    files = {str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(dest.rglob("*")) if p.is_file()}
    revision = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    (dest/"source_manifest.json").write_text(json.dumps(
        {"git_base":revision, "sha256":files}, indent=2)+"\n")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output", type=Path, default=ROOT/"runs/sharing/bundle")
    pack(arg.parse_args().output)
