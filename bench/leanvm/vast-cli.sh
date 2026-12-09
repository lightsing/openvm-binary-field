#!/bin/sh
set -eu
exec "${VAST_PYTHON:-$HOME/.local/share/vastai/current/bin/python}" "$(dirname -- "$0")/vast-cli.py" "$@"
