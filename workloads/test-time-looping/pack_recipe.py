"""Build reproducible, separate cluster snapshots without touching earlier runs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((ROOT / "configs/recipe_scaling.json").read_text())


def pack(name, dest):
    dest.mkdir(parents=True, exist_ok=False)

    def add(src, rel):
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, path)

    for file in ("pyproject.toml", "uv.lock", "run_recipe.sh"):
        add(HERE / file, file)
    for file in ("lt1", "conditioning", "recipe_scaling"):
        add(ROOT / f"configs/{file}.json", f"configs/{file}.json")
    for module in ("__init__", "model", "data", "lt0", "lt1", "looping", "lt_analysis",
                   "conditioning", "benchmarks", "contrast", "recipe_data", "recipe_scaling"):
        add(ROOT / f"looped_transolver/{module}.py", f"looped_transolver/{module}.py")
    add(ROOT / "scripts/trace_loop_scaling.py", "scripts/trace_loop_scaling.py")
    if name == "darcy8":
        old = ROOT / "runs/lt1-cluster-14f85589ea"
        config = json.loads((ROOT / "configs/lt1.json").read_text())
        for arm in CFG["arms_to_use"]:
            if arm == "LF8I":
                continue
            for s in config["seeds"]:
                for folder, ext in (("records", "json"), ("checkpoints", "pt")):
                    file = f"{arm}_seed{s}.{ext}"
                    add(old / folder / file, "baseline/" + file)
        for file in ("manifest.json", "test_c4_g33.npz", "test_c32_g33.npz"):
            add(ROOT / "data/darcy-fresh-20261225" / file, "fresh/" + file)
    (dest / "recipe.yaml").write_text(f"""name: recipe-scaling-{name}
command: bash run_recipe.sh {name}
backend: slurm
tags: [test-time-looping, recipe-scaling, {name}]
resources:
  nodes: 1
  gpus_per_node: 1
  time_limit_minutes: 180
environment:
  project: "."
""")
    manifest = {"git_base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sha256": {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(dest.rglob("*")) if p.is_file()}}
    (dest / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    for dataset in CFG["datasets"]:
        pack(dataset, ROOT / "runs/recipe-scaling" / f"bundle-{dataset}")
