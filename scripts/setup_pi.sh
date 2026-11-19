#!/usr/bin/env bash
# Run once on every Raspberry Pi (64-bit Raspberry Pi OS, Python >= 3.11).
# Installs the Python dependencies the ClientApp needs. The app code itself is
# NOT copied here: `flwr run` ships it to every SuperNode automatically.
set -euo pipefail

ARCH=$(uname -m)
if [[ "$ARCH" != "aarch64" ]]; then
  echo "Need a 64-bit OS (aarch64). Found $ARCH. PyTorch has no 32-bit ARM wheels." >&2
  exit 1
fi
python3 -c 'import sys; assert sys.version_info >= (3, 11), "Flower 1.44 needs Python >= 3.11"'

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git

python3 -m venv "$HOME/flenv"
source "$HOME/flenv/bin/activate"
pip install --upgrade pip
# On aarch64, PyPI's torch wheel is CPU-only, which is what a Pi needs.
pip install "torch>=2.2" "flwr>=1.44,<2.0" "flwr-datasets[vision]>=0.6" numpy pandas scikit-learn

python - <<'PY'
import torch, flwr
print("torch", torch.__version__, "| flwr", flwr.__version__, "| threads", torch.get_num_threads())
PY
echo "Done. Next: scripts/start_supernode.sh <SERVER_IP> <PARTITION_ID> <NUM_PARTITIONS>"
