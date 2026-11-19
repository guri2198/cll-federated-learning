# CLL Federated Learning: Project Notes

This file holds everything about the project: what we are building, how it works, the data, the hardware, what is done, what we learned and what we decided. Update it as the project moves. In every log table, add new rows at the top.

**Owner:** Gurpreet (Guri), Dixon IoT Lab, Plaksha
**Started:** 19 Nov 2026
**Repo:** [guri2198/cll-federated-learning](https://github.com/guri2198/cll-federated-learning) (private)
**Related:** [PROPOSAL.md](PROPOSAL.md) (plan for the manager), [README.md](README.md) (how to run the code), [docs/FLOWER_ARCHITECTURE.md](docs/FLOWER_ARCHITECTURE.md) (how Flower works)

---

## 1. Project at a glance

| Item | Current value |
| --- | --- |
| Goal | Train shared models across campus Raspberry Pis without moving their data |
| Assigned by | Manager, Nov 2026 (edge side, not server side) |
| Framework | Flower 1.44 + PyTorch |
| Architecture | Star: one server, Pis as clients |
| Status | Starter code tested in simulation; Pis not set up yet |
| Next milestone | Phase 1: run 20 rounds on the real Pis |

---

## 2. Learning notes

### 2.1 Federated learning in one line

Instead of bringing all data to one computer, send the model to each device, let it learn there, and bring back only what it learned.

### 2.2 Key terms

| Term | Meaning |
| --- | --- |
| Global model | The shared model on the server; a new version after every round |
| Local model | A Pi's copy of the global model after it trains on its own data |
| Client / node | A device that trains on its own data (each Pi) |
| Server / aggregator | Sends the global model out, collects local models, merges them |
| Round | One cycle: send global model, train locally, send back, merge |
| Local epochs | How many passes a Pi makes over its data in one round |
| FedAvg | Merge rule: weighted average of local models, weighted by number of examples |
| Non-IID | Each Pi's data looks different (different locations, classes, amounts) |
| SuperLink / SuperNode | Flower's names for the server process and the per-Pi client process |

### 2.3 How one round works

1. Server picks the Pis for this round.
2. Server sends them the global model.
3. Each Pi trains on its own data and gets a local model.
4. Each Pi sends back its local model and how many examples it used.
5. Server merges them (FedAvg) into the next global model. Repeat.

### 2.4 FedAvg with numbers

New global = sum over Pis of (Pi's share of the data x Pi's model).

| Pi | Examples | Share | Local weight | Share x weight |
| --- | --- | --- | --- | --- |
| Pi-1 | 100 | 0.1 | 0.60 | 0.06 |
| Pi-2 | 300 | 0.3 | 0.40 | 0.12 |
| Pi-3 | 600 | 0.6 | 0.55 | 0.33 |
| **New global** | 1000 | 1.0 | | **0.51** |

A Pi with more data gets more say.

### 2.5 Main problems in FL and the usual fixes

| Problem | Fix to try |
| --- | --- |
| Uneven data per Pi (non-IID) | FedProx, FedAdam, FedAvgM, FedBN |
| Slow Pis hold up the round | Fewer local epochs, partial participation, async FL |
| Too much network traffic | Smaller model, int8 or top-k updates |
| Updates can still leak information | TLS, secure aggregation, differential privacy |
| A broken or malicious Pi | Robust merge rules: Krum, median, trimmed mean |

### 2.6 My learning log

| Date | Topic | What I learned | Source |
| --- | --- | --- | --- |
| 19 Nov 2026 | FL basics | Global vs local model, rounds, FedAvg as a weighted average | Project guide doc |
| | | | |

---

## 3. Architecture

### 3.1 Current setup (star)

```mermaid
flowchart TB
    L["Laptop<br/>flwr run / ls / log / stop"] -->|"HTTP :8000"| SL
    subgraph S["Server: HPC CPU node"]
        SL["SuperLink<br/>listens on 0.0.0.0:8000"] -->|starts per run| SA["ServerApp<br/>strategy, merge, save results"]
    end
    P1["pi-01<br/>SuperNode + ClientApp"] -->|connects out| SL
    P2["pi-02<br/>SuperNode + ClientApp"] -->|connects out| SL
    P3["pi-03<br/>SuperNode + ClientApp"] -->|connects out| SL
    P4["pi-04<br/>SuperNode + ClientApp"] -->|connects out| SL
```

- Pis connect outward to the server on TCP 8000. Only that port needs to be open on the server.
- `flwr run` sends the app code to every Pi. Pis only need the Python packages installed.
- SuperLink and SuperNodes run all the time (systemd). ServerApp and ClientApps start and stop with each run.

### 3.2 Components

| Component | Runs on | Job | Port |
| --- | --- | --- | --- |
| SuperLink | Server | Coordinates runs, tracks which Pis are online | 8000 (HTTP, all traffic) |
| ServerApp (`pifl/server_app.py`) | Server, per run | Strategy, merging, central evaluation, saves results | Internal |
| SuperNode | Each Pi | Connects to the SuperLink, pulls work | Outbound to 8000; local API on 127.0.0.1:9094 |
| ClientApp (`pifl/client_app.py`) | Each Pi, per task | Local training and evaluation | Internal |
| `flwr` CLI | Laptop or server | Starts, lists, logs and stops runs | To 8000 |

### 3.3 Options for later

| Option | How it works | When |
| --- | --- | --- |
| Hierarchical | Pis in a zone merge first, then the HPC merges the zones | When there are many Pis across campus |
| Peer-to-peer | No server; Pis average with neighbours | Research track |
| Edge + HPC | The HPC also joins as a strong client, or handles heavy model parts | When models get too big for Pis |

### 3.4 Code layout

```
pifl/task.py          model, datasets, data splitting, train/test
pifl/client_app.py    runs on each Pi
pifl/server_app.py    runs on the server
pyproject.toml        app definition + all experiment settings
scripts/              Pi setup, start scripts, systemd units, plots, baselines
examples/             results from test runs
```

---

## 4. Data

### 4.1 Data inventory

| Dataset | Source | Where it lives | Format | Allowed to use | Status |
| --- | --- | --- | --- | --- | --- |
| Digits (8x8 handwritten) | scikit-learn, bundled | Inside the package | Images | Yes (public) | Tested |
| Fashion-MNIST | Hugging Face via Flower Datasets | Downloaded on each Pi | Images 28x28 | Yes (public) | Code ready, download not tested |
| CIFAR-10 | Hugging Face via Flower Datasets | Downloaded on each Pi | Images 32x32 colour | Yes (public) | Code ready, download not tested |
| CLL vehicle counts | YOLO + Kafka traffic pipeline | Kafka topics per camera | To confirm | To confirm with manager | Not started |
| CLL sensor data | To confirm | To confirm | To confirm | To confirm | Not started |

### 4.2 How data maps to Pis

- **Benchmark datasets:** each Pi gets one slice, set by `partition-id` (0 to N-1). `dirichlet-alpha` controls how uneven the slices are: 0.1 very uneven, 100 almost equal.
- **Own data:** each Pi reads its own CSV with `dataset='csv'` and `data-path` set on that Pi. The file never leaves the Pi.
- **Planned for CLL:** one Pi per camera location, each keeping a rolling window of its own Kafka topic.

### 4.3 Data notes

| Date | Note |
| --- | --- |
| | |

---

## 5. Hardware and environment

### 5.1 Devices

| Device | Hostname | IP | Model / RAM | OS | Partition ID | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Server | | | HPC CPU node | | n/a | Not set up |
| Pi 1 | pi-01 | | | 64-bit Raspberry Pi OS | 0 | Not set up |
| Pi 2 | pi-02 | | | 64-bit Raspberry Pi OS | 1 | Not set up |
| Pi 3 | pi-03 | | | 64-bit Raspberry Pi OS | 2 | Not set up |
| Pi 4 | pi-04 | | | 64-bit Raspberry Pi OS | 3 | Not set up |

### 5.2 Software requirements

| Item | Version | Why |
| --- | --- | --- |
| Raspberry Pi OS | 64-bit (Bookworm or newer) | PyTorch has no 32-bit ARM wheels |
| Python | 3.11 or newer | Required by Flower 1.44 |
| Flower | 1.44.0 (tested) | FL framework |
| PyTorch | 2.15 (tested on x86) | Model training |
| flwr-datasets | 0.6.1 | Benchmark dataset splitting |

---

## 6. Development log (what is built)

| Date | What | Status |
| --- | --- | --- |
| 19 Nov 2026 | `docs/FLOWER_ARCHITECTURE.md`: Flower components, message flow, ports, security, CLI | Done |
| 19 Nov 2026 | Private repo `guri2198/cll-federated-learning` created | Done |
| 19 Nov 2026 | `PROPOSAL.md` for the manager meeting | Done |
| 19 Nov 2026 | Starter project `pifl`: 8 strategies, non-IID splits, FedBN, central DP, per-Pi metrics, CSV mode, Pi setup scripts, systemd units, plotting, baselines | Tested in simulation and multi-node deployment on one machine |
| 19 Nov 2026 | Project guide doc (basics to state of the art) | Done |

### Feature status

- [x] FedAvg, FedProx, FedAdam, FedYogi, FedAvgM, FedMedian, FedTrimmedAvg, Krum
- [x] Dirichlet (non-IID) and IID data splits
- [x] Per-Pi metrics: loss, accuracy, training time, CPU temperature, update size
- [x] Own-data mode (CSV per Pi)
- [x] Central differential privacy option
- [ ] Run on real Pis
- [ ] Fashion-MNIST download tested on a Pi
- [ ] TLS and node authentication tested
- [ ] Kafka stream as a data source
- [ ] Grafana panel for round metrics
- [ ] Model for real CLL data (1D-CNN or LSTM for time series)

---

## 7. Experiments log

| Date | Run | Dataset | Split | Strategy | Rounds | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 19 Nov 2026 | baselines | Digits | alpha 0.1 | Pooled / local-only | 60 epochs | Pooled 98.3%; local-only mean 53.1% | Upper and lower bounds |
| 19 Nov 2026 | noniid-fedavgm | Digits | alpha 0.1 | FedAvgM 0.9 | 30 | 95.8% final; 90% at round 6 | Simulation, 4 clients |
| 19 Nov 2026 | noniid-fedadam | Digits | alpha 0.1 | FedAdam lr 0.01 | 30 | 96.7% final; 90% at round 8 | Simulation, 4 clients |
| 19 Nov 2026 | noniid-fedprox | Digits | alpha 0.1 | FedProx mu 0.1 | 30 | 96.7% final; 90% at round 8 | Simulation, 4 clients |
| 19 Nov 2026 | noniid-fedavg | Digits | alpha 0.1 | FedAvg | 30 | 97.2% final; 90% at round 12 | Simulation, 4 clients |
| 19 Nov 2026 | iid-fedavg | Digits | IID | FedAvg | 30 | 96.9% final; 90% at round 2 | Simulation, 4 clients |

Summary and commands to reproduce: `examples/digits-noniid/README.md`. One seed on an easy dataset; treat as a pipeline check.

---

## 8. Decisions log

| Date | Decision | Why | Status |
| --- | --- | --- | --- |
| 19 Nov 2026 | Private repo under guri2198 | Unpublished lab work; can be made public or moved to the lab org later | Done |
| 19 Nov 2026 | GroupNorm instead of BatchNorm by default | No running statistics to average; behaves better with uneven data and FedAdam | Proposed |
| 19 Nov 2026 | Star architecture first | Simplest; hierarchical only when the Pi count grows | Proposed, confirm with manager |
| 19 Nov 2026 | Flower instead of NVIDIA FLARE | pip install on 64-bit Pis, plain PyTorch, same code for simulation and deployment | Proposed, confirm with manager |

---

## 9. Open questions and next steps

- [ ] Goal agreed with manager: demo, research paper, or a running campus system?
- [ ] Which CLL data can we use (camera vehicle counts, sensor telemetry)?
- [ ] How many Pis, Pi 4 or Pi 5, how much RAM?
- [ ] Which HPC CPU node hosts the server; open TCP 8000 on it
- [ ] Timeline and review date
- [ ] Flash 64-bit OS on each Pi, run `scripts/setup_pi.sh`
- [ ] First real run: 20 rounds of FedAvg on the Pis

---

## 10. Problems and fixes

| Date | Problem | Cause | Fix |
| --- | --- | --- | --- |
| 19 Nov 2026 | Two SuperNodes on one machine, only one connected | Both tried local port 9094 | Set `RUNTIME_PORT` per SuperNode (only needed on one machine; each Pi can use 9094) |
| 19 Nov 2026 | `flwr run` failed with "uv sync failed" | Flower installs app dependencies per run by default | Set `FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1`, or start the SuperLink with `--disable-runtime-dependency-installation` |
| 19 Nov 2026 | Dependency error: flwr 1.44 needs Python 3.11+ | `requires-python` was too loose | Set `requires-python = ">=3.11"` |
| 19 Nov 2026 | Old tutorials use ports 9091 to 9093 and `start_client` | Written for Flower before 2026 | Flower 1.44 uses one HTTP port (8000) and `flwr run` |

---

## 11. Commands cheat sheet

```bash
# Simulation (any machine)
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
flwr run . --stream --federation-config "num-supernodes=4" --run-config "dataset='digits' num-server-rounds=5"

# Server
./scripts/start_superlink.sh

# Each Pi: <server-ip> <partition-id> <num-partitions> [csv-path]
./scripts/start_supernode.sh 10.1.40.XX 0 4

# Launch and manage runs (needs [superlink.pi-cluster] in ~/.flwr/config.toml)
flwr run . pi-cluster --stream
flwr run . pi-cluster --stream --run-config "strategy='fedprox' proximal-mu=0.1"
flwr ls pi-cluster
flwr log <RUN_ID> pi-cluster
flwr stop <RUN_ID> pi-cluster

# Results
python scripts/plot_results.py ~/pifl-results/*.json --out comparison.png
python scripts/baselines.py --dataset digits --num-partitions 4 --alpha 0.1 --epochs 60
```

---

## 12. References

| Resource | Link |
| --- | --- |
| Project guide doc (basics to state of the art) | [Federated Learning on a Raspberry Pi Cluster](https://claude.ai/artifact/QqU5QATMPmYghxo6RNeNf5) |
| FedAvg paper (McMahan et al., 2017) | [arXiv 1602.05629](https://arxiv.org/abs/1602.05629) |
| Advances and Open Problems in FL (Kairouz et al.) | [arXiv 1912.04977](https://arxiv.org/abs/1912.04977) |
| FedProx (Li et al., 2020) | [arXiv 1812.06127](https://arxiv.org/abs/1812.06127) |
| Flower blog and release notes | [flower.ai/blog](https://flower.ai/blog/) |
| Flower Raspberry Pi 5 benchmark | [Raspberry Pi 5: Ready for Federated Vision](https://flower.ai/blog/2023-12-07-raspberrypi-is-ready-for-fl) |
