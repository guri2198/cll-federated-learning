#!/usr/bin/env bash
# Run on the server (HPC node or a laptop). Pis connect to it on TCP 8000.
# Dependencies are pre-installed, so per-run dependency installation is turned off.
set -euo pipefail
[[ -f "$HOME/flenv/bin/activate" ]] && source "$HOME/flenv/bin/activate"
PORT="${PORT:-8000}"
mkdir -p "$HOME/flwr-state"
exec flower-superlink \
  --insecure \
  --host 0.0.0.0 --port "$PORT" \
  --database "$HOME/flwr-state/state.db" \
  --disable-runtime-dependency-installation
# For TLS (do this before leaving it running unattended):
#   replace --insecure with
#   --ssl-ca-certfile certs/ca.crt --ssl-certfile certs/server.pem --ssl-keyfile certs/server.key
# and add --enable-supernode-auth to only allow registered Pis.
