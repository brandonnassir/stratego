#!/usr/bin/env bash
# Launch the Stratego web client (webapp2).
#
# Arguments are passed straight through to `webapp2.server`, so:
#   ./run.sh              one player, loopback only
#   ./run.sh --lan        two players on this wi-fi; prints the address to share
#
# The engine needs Python 3.10+ (it uses `X | None` annotations) and numpy.
# This script finds an interpreter that satisfies both, preferring the
# project's own virtualenv and falling back to a system Python borrowing the
# virtualenv's site-packages if the venv's interpreter symlink is broken.

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

usable() {
  "$1" - <<'PY' >/dev/null 2>&1
import sys
assert sys.version_info >= (3, 10)
import numpy
PY
}

PY=""
EXTRA_PATH=""

if [ -x "$ROOT/.venv/bin/python" ] && usable "$ROOT/.venv/bin/python"; then
  PY="$ROOT/.venv/bin/python"
else
  # The venv interpreter is missing or has no numpy. Try each system Python
  # with the venv's site-packages on PYTHONPATH.
  VENV_SITE="$(ls -d "$ROOT"/.venv/lib/python3.*/site-packages 2>/dev/null | head -1 || true)"
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    BIN="$(command -v "$candidate" || true)"
    [ -n "$BIN" ] || continue
    if usable "$BIN"; then PY="$BIN"; break; fi
    if [ -n "$VENV_SITE" ] && PYTHONPATH="$VENV_SITE" usable "$BIN"; then
      PY="$BIN"; EXTRA_PATH="$VENV_SITE"; break
    fi
  done
fi

if [ -z "$PY" ]; then
  echo "No Python 3.10+ with numpy was found." >&2
  echo "Install one, then:  pip install -r requirements.txt" >&2
  exit 1
fi

echo "  interpreter  $PY"
export PYTHONPATH="${EXTRA_PATH:+$EXTRA_PATH:}$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# A LAN game is only as alive as the machine hosting it: an idle-sleep timer
# firing mid-game takes the server, and the other player's connection, down
# with it. On a Mac, `caffeinate -i` holds off idle sleep for exactly as long
# as the server runs. A closed lid still sleeps the machine.
KEEPAWAKE=""
case " $* " in
  *" --lan "*)
    if [ "$(uname -s)" = Darwin ] && command -v caffeinate >/dev/null 2>&1; then
      KEEPAWAKE="caffeinate -i"
      echo "  keepawake    idle sleep held off while the server runs"
    fi
    ;;
esac
# shellcheck disable=SC2086  # KEEPAWAKE is deliberately word-split
exec $KEEPAWAKE "$PY" -m webapp2.server "$@"
