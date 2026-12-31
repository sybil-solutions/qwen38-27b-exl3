#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="${1:-$HOME/models}"
mkdir -p "$OUT_DIR"

python3 - "$OUT_DIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

out = Path(sys.argv[1]).expanduser()
print("Downloading turboderp/Qwen3.8-27B-exl3 @ SCP_3.00bpw (550c12cf3cad, 12.16 GiB)...")
snapshot_download(
  repo_id="turboderp/Qwen3.8-27B-exl3",
  revision="550c12cf3cad8d787c70ec7db38a5682fee8c886",
  local_dir=str(out / "qwen38-27b-exl3-scp3.0bpw"),
)
print("Downloading incoai/Qwen3.8-27B-DFlash2 (d66211060e65, 3.6 GiB)...")
snapshot_download(
  repo_id="incoai/Qwen3.8-27B-DFlash2",
  revision="d66211060e653c1629d7570274dc1460eff0a71f",
  local_dir=str(out / "qwen38-27b-dflash2"),
)
print("Done!")
PY
