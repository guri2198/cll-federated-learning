#!/usr/bin/env bash
# Run on each Pi:  ./start_supernode.sh <SERVER_IP> <PARTITION_ID> <NUM_PARTITIONS> [DATA_PATH]
#   PARTITION_ID must be unique per Pi: 0, 1, 2, ... NUM_PARTITIONS-1
#   DATA_PATH is only needed for dataset="csv" (your own local data).
#   RUNTIME_PORT (env, default 9094): change it only when running several
#   SuperNodes on one machine, e.g. the HPC acting as extra clients.
set -euo pipefail
SERVER_IP="$1"; PID="$2"; NUM="$3"; DATA_PATH="${4:-}"
[[ -f "$HOME/flenv/bin/activate" ]] && source "$HOME/flenv/bin/activate"
NODE_CONFIG="partition-id=$PID num-partitions=$NUM"
[[ -n "$DATA_PATH" ]] && NODE_CONFIG="$NODE_CONFIG data-path=\"$DATA_PATH\""
exec flower-supernode \
  --insecure \
  --superlink "$SERVER_IP:8000" \
  --port "${RUNTIME_PORT:-9094}" \
  --node-config "$NODE_CONFIG"
# With TLS: replace --insecure with --root-certificates certs/ca.crt
# With node auth: add --auth-supernode-private-key keys/pi.key --auth-supernode-public-key keys/pi.pub
