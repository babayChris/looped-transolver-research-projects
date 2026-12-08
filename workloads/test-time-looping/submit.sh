#!/usr/bin/env bash
# Snapshot the looped_transolver package, configs and protocol into this folder, record
# checksums and the git state, then submit the given job config with cluster.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
if [ -e "$here/.venv" ]; then  # a local test environment would be uploaded with the snapshot
  echo "remove $here/.venv before submitting (it is a local uv cache)" >&2; exit 1
fi
rm -rf "$here/looped_transolver" "$here/configs" "$here/protocol"
mkdir -p "$here/configs" "$here/protocol"
rsync -a --exclude __pycache__ "$root/looped_transolver/" "$here/looped_transolver/"
cp "$root"/configs/lt*.json "$here/configs/"
cp "$root/docs/test-time-looping/protocol.md" "$here/protocol/"
( cd "$here" && python3 - "$root" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
root = sys.argv[1]
git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True).stdout.strip()
files = sorted(p for d in ("looped_transolver", "configs", "protocol") for p in Path(d).rglob("*") if p.is_file())
json.dump({"git_head": git("rev-parse", "HEAD"), "git_dirty": git("status", "--porcelain").splitlines(),
           "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},
          open("source_manifest.json", "w"), indent=2)
PY
)
