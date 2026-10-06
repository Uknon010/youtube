#!/usr/bin/env bash
# Bootstrap a clean machine for Phase 1 (no GPU, no model weights, no paid APIs).
#
#   bash scripts/bootstrap.sh          # system ffmpeg via apt (needs sudo)
#   bash scripts/bootstrap.sh --no-sudo  # python deps + imageio-ffmpeg wheel only
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> youtube-ai-factory bootstrap (Phase 1: CPU only, no weights)"

PYTHON=${PYTHON:-python3}
$PYTHON -m pip install --quiet --upgrade pip

if [ "${1:-}" = "--no-sudo" ]; then
  echo "==> installing python dependencies + ffmpeg wheel fallback"
  $PYTHON -m pip install --quiet -r requirements.txt
  $PYTHON - <<'EOF'
import imageio_ffmpeg, os
path = imageio_ffmpeg.get_ffmpeg_exe()
print(f"    ffmpeg fallback at: {path}")
os.environ.setdefault("YAF_FFMPEG_BINARY", path)
EOF
else
  echo "==> installing system ffmpeg (sudo)"
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y ffmpeg
  else
    echo "    apt-get not found; falling back to the imageio-ffmpeg wheel"
    $PYTHON -m pip install --quiet imageio-ffmpeg
  fi
  echo "==> installing python dependencies"
  $PYTHON -m pip install --quiet -r requirements.txt
fi

if [ ! -f .env ]; then
  echo "==> creating .env from the example"
  cp .env.example .env
fi

echo "==> verifying the environment"
$PYTHON scripts/verify_env.py

echo
echo "Done. Try the offline pipeline:"
echo "  python main.py mock-pipeline"
