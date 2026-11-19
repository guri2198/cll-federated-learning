# CLL Federated Learning: Raspberry Pi cluster

Flower 1.44 + PyTorch starter project for the Campus as a Living Lab (CLL)
edge cluster at Dixon IoT Lab. One server runs the Flower SuperLink; every
Raspberry Pi runs a SuperNode and trains on its own data. Only model weights
cross the network.

See [PROPOSAL.md](PROPOSAL.md) for the project plan and [PROJECT_NOTES.md](PROJECT_NOTES.md) for the running notes: learning, architecture, data, hardware, experiments and decisions. [docs/FLOWER_ARCHITECTURE.md](docs/FLOWER_ARCHITECTURE.md) explains how Flower works and how this repo maps onto it.

Tested on 19 Nov 2026 with Flower 1.44.0 and PyTorch 2.15, both as a
4-client simulation and as a real SuperLink + 4 SuperNode deployment.

## What's in it

```
pyproject.toml            app definition + every experiment knob (run config)
pifl/task.py              model (small CNN), datasets, non-IID partitioning, train/test
pifl/client_app.py        runs on each Pi: local training + local evaluation
pifl/server_app.py        runs on the server: strategy, rounds, central eval, saves results
scripts/setup_pi.sh       one-time install on each Pi
scripts/start_superlink.sh
scripts/start_supernode.sh
scripts/systemd/          service files for the server and the Pis
scripts/flwr_config_example.toml
scripts/plot_results.py   compare runs (accuracy per round + summary table)
scripts/baselines.py      pooled and local-only baselines
docs/FLOWER_ARCHITECTURE.md  how Flower 1.44 is built (SuperLink, SuperNode, apps, messages, ports)
```

Features:

- Strategies: FedAvg, FedProx, FedAdam, FedYogi, FedAvgM, FedMedian, FedTrimmedAvg, Krum
- Non-IID data: Dirichlet label split with adjustable alpha, or IID
- FedBN (keep normalisation layers local), central differential privacy
- Per-round and per-Pi metrics: loss, accuracy, training time (slowest Pi), CPU temperature (hottest Pi), update size
- Datasets: `digits` (offline, for smoke tests), `fashion-mnist`, `cifar10`, `csv` (your own data, one file per Pi)

## Quick start (simulation, any Linux/macOS machine)

```bash
python3 -m venv ~/flenv && source ~/flenv/bin/activate     # Python >= 3.11
pip install -e . "flwr[simulation]"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
flwr run . --stream --federation-config "num-supernodes=4" \
  --run-config "dataset='digits' num-server-rounds=5"
```

Results land in `~/pifl-results/`.

## Real cluster

1. Each Pi (64-bit Raspberry Pi OS):
   `git clone https://github.com/guri2198/cll-federated-learning.git ~/cll-federated-learning`,
   then `cd ~/cll-federated-learning && ./scripts/setup_pi.sh`
2. Server: `./scripts/start_superlink.sh` and open TCP 8000
3. Each Pi: `./scripts/start_supernode.sh <SERVER_IP> <PARTITION_ID> <NUM_PARTITIONS>`
   (unique partition id per Pi, 0..N-1; then install the systemd unit)
4. Launch machine: add `scripts/flwr_config_example.toml` to `~/.flwr/config.toml`
5. `flwr run . pi-cluster --stream`

Set `min-nodes` to the number of Pis.

## Experiments

Override any key in `[tool.flwr.app.config]`:

```bash
flwr run . pi-cluster --stream --run-config "strategy='fedprox' proximal-mu=0.1 dirichlet-alpha=0.1 run-name='prox-a01'"
flwr run . pi-cluster --stream --run-config "strategy='fedadam' server-lr=0.01"
flwr run . pi-cluster --stream --run-config "norm='batch' fedbn=true"
flwr run . pi-cluster --stream --run-config "dp-noise=0.5 dp-clip=5.0"
python scripts/baselines.py --dataset digits --num-partitions 4 --alpha 0.1 --epochs 60
python scripts/plot_results.py ~/pifl-results/*.json --out comparison.png
```

## Using your own data (`dataset='csv'`)

Put a CSV on each Pi with numeric feature columns and a final `label`
column, then start that Pi's SuperNode with its path:

```bash
./scripts/start_supernode.sh <SERVER_IP> 0 4 /home/pi/data/local.csv
```

The bundled CNN treats a row as a 1xF signal. For real sensor or traffic
data, replace `Net` in `pifl/task.py` with a model that fits (a 1D-CNN or a
small LSTM for time series), and set `central-eval = false` unless the
server has a public test set.

## Notes

- Flower 1.44 needs Python 3.11+. PyTorch needs a 64-bit (aarch64) OS on the Pi.
- The SuperLink uses one HTTP port (8000). Guides that open 9091-9093 are for older Flower.
- `--insecure` is for the lab LAN only. Turn on TLS and SuperNode authentication
  (see comments in the start scripts) before leaving it running.
