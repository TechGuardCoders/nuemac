#!/usr/bin/env bash
# Side-by-side zero-disruption staging helper for Nuemac v3 HKV NVMe Direct-I/O L4 canary nodes.
#
# Does NOT stop or restart any live server. Stages `feat/hkv-nvme-l4` into a separate sibling
# directory (`~/.nuemac/nuemac-<family>-hkv/`), runs the 9/9 Metal + F_NOCACHE test suite on the
# target Mac's existing Nuemac venv, takes a timestamped backup of the live serve script, and
# generates an opt-in canary serve script (`~/.nuemac/<family>-hkv-canary-serve.sh`) plus exact
# cutover and <15s rollback commands.
#
# Usage (from imran-ws01):
#   bash scripts/hkv_canary_stage.sh mini4 qwen4 16 262144
#   bash scripts/hkv_canary_stage.sh studio2 mistral5 24 262144
set -euo pipefail

HOST="${1:?usage: hkv_canary_stage.sh <ssh-host> <qwen4|mistral5> <slots> <ctx>}"
FAMILY="${2:?qwen4 or mistral5}"
SLOTS="${3:?target slots, e.g. 16 or 24}"
CTX="${4:-262144}"
REFRESH="${5:-}"
HOT_WINDOW="${6:-}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STAGE_SUB="nuemac-${FAMILY}-hkv"

case "$FAMILY" in
  qwen4)
    LIVE_ENGINE_SUB="nuemac-qwen4-v31"
    LIVE_SERVE_NAME="qwen4-v3-serve.sh"
    VENV_SUB="venv-v3"
    REFRESH="${REFRESH:-4}"
    HOT_WINDOW="${HOT_WINDOW:-512}"
    ;;
  mistral5)
    LIVE_ENGINE_SUB="nuemac-mistral5-v31"
    LIVE_SERVE_NAME="mistral5-serve.sh"
    VENV_SUB="venv-v3-088"
    REFRESH="${REFRESH:-16}"
    HOT_WINDOW="${HOT_WINDOW:-2048}"
    ;;
  *)
    echo "Unsupported family: $FAMILY (use qwen4 or mistral5)" >&2
    exit 1
    ;;
esac

echo "[1/4] Creating side-by-side staging tree on ${HOST}:~/.nuemac/${STAGE_SUB} (live engine untouched)..."
ssh "$HOST" "mkdir -p ~/.nuemac/${STAGE_SUB} && rsync -a --delete ~/.nuemac/${LIVE_ENGINE_SUB}/ ~/.nuemac/${STAGE_SUB}/"

echo "[2/4] Overlaying verified feat/hkv-nvme-l4 files onto ${HOST}:~/.nuemac/${STAGE_SUB}..."
scp -q \
  "${REPO_DIR}/engine/hkv_l4.py" \
  "${REPO_DIR}/engine/fitq2_loader.py" \
  "${HOST}:~/.nuemac/${STAGE_SUB}/engine/"
ssh "$HOST" "mkdir -p ~/.nuemac/${STAGE_SUB}/engine/nuekernels"
scp -q \
  "${REPO_DIR}/engine/nuekernels/fitq2.py" \
  "${HOST}:~/.nuemac/${STAGE_SUB}/engine/nuekernels/fitq2.py"
scp -q \
  "${REPO_DIR}/engine/families/qwen4/__init__.py" \
  "${HOST}:~/.nuemac/${STAGE_SUB}/engine/families/qwen4/__init__.py"
scp -q \
  "${REPO_DIR}/engine/families/mistral5/__init__.py" \
  "${HOST}:~/.nuemac/${STAGE_SUB}/engine/families/mistral5/__init__.py"
ssh "$HOST" "mkdir -p ~/.nuemac/${STAGE_SUB}/tests"
scp -q \
  "${REPO_DIR}/tests/test_hkv_l4.py" \
  "${HOST}:~/.nuemac/${STAGE_SUB}/tests/test_hkv_l4.py"

echo "[3/4] Running Apple Silicon Metal + F_NOCACHE unit tests on ${HOST} (live server untouched)..."
ssh "$HOST" "cd ~/.nuemac/${STAGE_SUB} && ~/.nuemac/${VENV_SUB}/bin/python -m unittest -v tests/test_hkv_l4.py"

echo "[4/4] Backing up live serve script & generating opt-in canary serve script..."
TS="$(date -u +%Y%m%d-%H%M%S)"
ssh "$HOST" bash -s "$LIVE_SERVE_NAME" "$LIVE_ENGINE_SUB" "$STAGE_SUB" "$FAMILY" "$SLOTS" "$CTX" "$REFRESH" "$HOT_WINDOW" "$TS" <<'EOF'
set -euo pipefail
LIVE_SERVE="$HOME/.nuemac/$1"
LIVE_SUB="$2"
STAGE_SUB="$3"
FAMILY="$4"
SLOTS="$5"
CTX="$6"
REFRESH="$7"
HOT_WINDOW="$8"
TS="$9"

if [ ! -f "$LIVE_SERVE" ]; then
  echo "ERROR: live serve script not found at $LIVE_SERVE" >&2
  exit 1
fi

BAK="${LIVE_SERVE}.bak-pre-hkv-${TS}"
cp -p "$LIVE_SERVE" "$BAK"

CANARY="$HOME/.nuemac/${FAMILY}-hkv-canary-serve.sh"
cp -p "$LIVE_SERVE" "$CANARY"

python3 - "$CANARY" "$LIVE_SUB" "$STAGE_SUB" "$FAMILY" "$SLOTS" "$CTX" "$REFRESH" "$HOT_WINDOW" <<'PY'
import re, sys
from pathlib import Path

p = Path(sys.argv[1])
live_sub, stage_sub, family, slots, ctx, refresh, hot_window = sys.argv[2:]
txt = p.read_text(encoding="utf-8")
txt = txt.replace(live_sub, stage_sub)
txt = re.sub(r"--slots\s+\d+", f"--slots {slots}", txt)
txt = re.sub(r"--ctx\s+\d+", f"--ctx {ctx}", txt)
txt = re.sub(r"--prefix-cache-dir\s+\"[^\"]+\"", f"--prefix-cache-dir \"$HOME/.nuemac/prefix-cache-{family}-hkv\"", txt)
txt = re.sub(r"--prefix-cache-gb\s+\S+", "--prefix-cache-gb 0", txt)
txt = re.sub(r"--peer-cache-url\s+\"[^\"]+\"\s*\\\\?\n?", "", txt)
env_block = (
    f"export NUEMAC_HKV_L4=1\n"
    f"export NUEMAC_HKV_DIR=\"$HOME/.nuemac/hkv-l4-{family}\"\n"
    f"export NUEMAC_HKV_HOT_WINDOW={hot_window}\n"
    f"export NUEMAC_HKV_REFRESH_INTERVAL={refresh}\n"
)
txt = txt.replace("set -euo pipefail\n", "set -euo pipefail\n" + env_block, 1)
p.write_text(txt, encoding="utf-8")
PY
chmod +x "$CANARY"
bash -n "$CANARY"
echo "Backup saved:  $BAK"
echo "Canary script: $CANARY"
EOF

echo ""
echo "=== STAGING COMPLETE (LIVE SERVER STILL UNTOUCHED) ==="
echo "To activate canary when window opens:"
echo "  ssh ${HOST} 'cp -p ~/.nuemac/${FAMILY}-hkv-canary-serve.sh ~/.nuemac/${LIVE_SERVE_NAME} && launchctl kickstart -k gui/\$(id -u)/<plist-label>'"
echo "To roll back in <15s:"
echo "  ssh ${HOST} 'cp -p ~/.nuemac/${LIVE_SERVE_NAME}.bak-pre-hkv-${TS} ~/.nuemac/${LIVE_SERVE_NAME} && launchctl kickstart -k gui/\$(id -u)/<plist-label>'"
