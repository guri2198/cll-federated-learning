# Flower Architecture

How the Flower framework is put together, and how this project uses it. Written against **Flower 1.44.0** (checked against the installed package on 19 Nov 2026). Flower changed a lot during 2026, so tutorials older than that often show commands that no longer work.

---

## 1. The big picture

Flower splits a federated system into two kinds of parts:

- **Long-running infrastructure** that you start once and leave running: the **SuperLink** (server side) and one **SuperNode** per device.
- **Short-lived apps** that you write and launch per experiment: the **ServerApp** and the **ClientApp**.

You change experiments by launching new apps. The infrastructure on the Pis stays untouched.

```mermaid
flowchart TB
    CLI["flwr CLI<br/>(your laptop)"] -->|"flwr run, ls, log, stop"| SL

    subgraph SERVER["Server machine (HPC CPU node)"]
        SL["SuperLink<br/>long-running coordinator"]
        SA["ServerApp<br/>your strategy code, one per run"]
        SL -->|starts per run| SA
        SA <-->|messages via Grid| SL
    end

    subgraph PI1["Raspberry Pi 1"]
        SN1["SuperNode<br/>long-running agent"]
        CA1["ClientApp<br/>your training code"]
        SN1 -->|starts per task| CA1
    end

    subgraph PI2["Raspberry Pi 2"]
        SN2["SuperNode"]
        CA2["ClientApp"]
        SN2 -->|starts per task| CA2
    end

    SN1 -->|"connects out, HTTP :8000"| SL
    SN2 -->|"connects out, HTTP :8000"| SL
```

---

## 2. The four main components

| Component | Type | Runs on | What it does | In this repo |
| --- | --- | --- | --- | --- |
| **SuperLink** | Infrastructure, always on | Server | Accepts SuperNode connections, keeps the list of online nodes, queues messages, stores run state (in memory or SQLite), starts ServerApps | `scripts/start_superlink.sh` |
| **SuperNode** | Infrastructure, always on | Each Pi | Connects out to the SuperLink, pulls tasks addressed to it, starts the ClientApp, sends replies back | `scripts/start_supernode.sh`, `scripts/systemd/` |
| **ServerApp** | Your code, per run | Server | Holds the global model, picks nodes, sends train/evaluate messages, merges replies with a strategy | `pifl/server_app.py` |
| **ClientApp** | Your code, per task | Each Pi | Receives the global model, trains or evaluates on local data, replies with weights and metrics | `pifl/client_app.py` |

Helper process: **SuperExec** (`flower-superexec`). The SuperLink and SuperNodes use it to launch ServerApps and ClientApps as separate processes. You don't start it yourself in the default setup.

---

## 3. How one round flows

```mermaid
sequenceDiagram
    participant S as ServerApp (strategy)
    participant L as SuperLink
    participant N as SuperNode (Pi)
    participant C as ClientApp (Pi)

    S->>L: TRAIN message + global weights, to selected nodes
    N->>L: polls for work (outbound HTTP)
    L-->>N: TRAIN message
    N->>C: start ClientApp, hand over message
    C->>C: load weights, train on local data
    C-->>N: reply: new weights + metrics
    N->>L: send reply
    L-->>S: replies from all selected nodes
    S->>S: aggregate (FedAvg etc.) into new global model
    S->>L: EVALUATE message + new global weights
    Note over S,C: same path; ClientApp tests on local data and replies with metrics
```

Key point: **SuperNodes always connect outward** to the SuperLink. The server never opens a connection to a Pi, so Pis can sit behind NAT or on another network, and only one port must be open on the server.

---

## 4. The Message API (how apps talk)

Flower apps exchange **Messages**. Each message has a type and content.

| Message type | Sent by | Handled on the client by | Purpose |
| --- | --- | --- | --- |
| `TRAIN` | ServerApp | `@app.train()` | Train the model on local data |
| `EVALUATE` | ServerApp | `@app.evaluate()` | Test the global model on local data |
| `QUERY` | ServerApp | `@app.query()` | Ask a node for anything else (data stats, health) |

Message content is a **RecordDict** made of three record types:

| Record | Holds | Example in this repo |
| --- | --- | --- |
| `ArrayRecord` | Model weights (tensors / arrays) | `ArrayRecord(model.state_dict())` |
| `MetricRecord` | Numbers to report (int, float, or lists of them) | loss, accuracy, train time, CPU temperature |
| `ConfigRecord` | Settings sent with a task | learning rate, FedProx `proximal-mu` |

Minimal ClientApp shape (simplified from `pifl/client_app.py`):

```python
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    loss = train_fn(model, local_data, lr=msg.content["config"]["lr"])
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": loss, "num-examples": len(local_data)}),
    })
    return Message(content=content, reply_to=msg)
```

Minimal ServerApp shape (simplified from `pifl/server_app.py`):

```python
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    strategy = FedAvg(fraction_train=1.0, min_available_nodes=4)
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=20,
        train_config=ConfigRecord({"lr": 0.01}),
    )
```

`num-examples` in the client's metrics is what FedAvg uses to weight each Pi.

---

## 5. Context: what each app knows about itself

Every app function receives a `Context`.

| Field | Where it comes from | Example |
| --- | --- | --- |
| `run_config` | `[tool.flwr.app.config]` in `pyproject.toml`, overridden by `flwr run --run-config` | `strategy`, `lr`, `num-server-rounds` |
| `node_config` | `--node-config` when starting a SuperNode | `partition-id=0 num-partitions=4 data-path="/data/a.csv"` |
| `state` | Kept by the SuperNode between rounds of the same run | FedBN stores each Pi's own normalisation layers here |
| `run_id`, `node_id` | Set by Flower | Identify the run and the node |

`run_config` is the same for every node. `node_config` is different on each Pi; that is how each Pi knows which data is its own.

---

## 6. The Grid and strategies

- The **Grid** is the ServerApp's handle on the federation: `get_node_ids()`, `send_and_receive()`, `push_messages()`, `pull_messages()`. You only need it directly when writing a custom algorithm.
- A **Strategy** wraps the round loop for you. `strategy.start(...)` selects nodes, sends messages through the Grid, aggregates replies, runs evaluation and returns a `Result` with the final weights and all metrics per round.

Strategies built into Flower 1.44 (`flwr.serverapp.strategy`):

| Group | Strategies |
| --- | --- |
| Standard | `FedAvg`, `FedProx`, `FedAvgM` |
| Adaptive server optimisers | `FedAdam`, `FedYogi`, `FedAdagrad` |
| Robust to bad clients | `Krum`, `MultiKrum`, `Bulyan`, `FedMedian`, `FedTrimmedAvg` |
| Fairness | `QFedAvg` |
| Tree models | `FedXgbBagging`, `FedXgbCyclic` |
| Differential privacy wrappers | `DifferentialPrivacyServerSideFixedClipping`, `DifferentialPrivacyServerSideAdaptiveClipping`, `DifferentialPrivacyClientSideFixedClipping`, `DifferentialPrivacyClientSideAdaptiveClipping` |

Client-side **mods** (`flwr.clientapp.mod`) wrap a ClientApp to add behaviour without changing its code: `LocalDpMod` (local differential privacy), `fixedclipping_mod`, `adaptiveclipping_mod`, and size-logging mods. Secure aggregation (SecAgg+) is available through `SecAggPlusWorkflow` with `secaggplus_mod`.

---

## 7. Simulation vs deployment

The same ServerApp and ClientApp code runs in both modes.

| | Simulation runtime | Deployment runtime |
| --- | --- | --- |
| Where | One machine (laptop or HPC) | Real devices: server + Pis |
| Clients | Virtual SuperNodes run as Ray actors | One real SuperNode per Pi |
| Start | `flwr run . --federation-config "num-supernodes=4"` | Start SuperLink and SuperNodes, then `flwr run . pi-cluster` |
| Use for | Debugging, large sweeps, hundreds of clients | Real hardware, real network, real data |
| Partition IDs | Assigned automatically | Set by hand per Pi with `--node-config` |

Rule for this project: get it working in simulation first, then move to the Pis.

---

## 8. Networking and ports (Flower 1.44)

Flower moved its communication from gRPC to HTTP during 1.34 to 1.44.

| Process | Listens on | Who connects | Notes |
| --- | --- | --- | --- |
| SuperLink | `--host 0.0.0.0 --port 8000` (default 127.0.0.1:8000) | SuperNodes and the `flwr` CLI | One port for everything; open TCP 8000 on the server |
| SuperNode | 127.0.0.1:9094 (`--port`) | Only local processes on the Pi | Change the port only if several SuperNodes share one machine |
| Local simulation SuperLink | 127.0.0.1:39091 | The `flwr` CLI | Started automatically by `flwr run` |

Older guides that open ports 9091, 9092 and 9093 describe the pre-2026 setup.

---

## 9. Apps travel with the run (FAB)

`flwr run` packs the project into a **Flower App Bundle (FAB)** and sends it to the SuperLink, which forwards it to every SuperNode. The Pis never need the project code copied to them.

The Pis do need the Python dependencies (PyTorch, flwr-datasets). Two ways:

| Approach | How | Use when |
| --- | --- | --- |
| Pre-installed (this repo's choice) | `scripts/setup_pi.sh` installs them once; SuperNodes don't install anything per run (their default) | Pis with limited bandwidth and storage |
| Installed per run | Flower creates an environment per run with `uv` from the app's `pyproject.toml` | Fast machines, changing dependencies |

On the server, runtime installation is on by default. This repo turns it off with `--disable-runtime-dependency-installation` (or the environment variable `FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1`).

---

## 10. Configuration files

| File | Lives on | Holds |
| --- | --- | --- |
| `pyproject.toml` | The project | App name, publisher, ServerApp/ClientApp entry points, dependencies, run config defaults |
| `~/.flwr/config.toml` | The machine you run `flwr` from | Named SuperLink connections (since Flower 1.26) |

Example connection entry for the Pi cluster:

```toml
[superlink.pi-cluster]
address = "10.1.40.XX:8000"
insecure = true
```

---

## 11. Security options

| Feature | Flags | Protects against |
| --- | --- | --- |
| TLS | SuperLink: `--ssl-ca-certfile`, `--ssl-certfile`, `--ssl-keyfile`. SuperNode: `--root-certificates` | Eavesdropping on the network |
| SuperNode authentication | SuperLink: `--enable-supernode-auth`. SuperNode: `--auth-supernode-private-key`, `--auth-supernode-public-key`. Register keys with `flwr supernode register` | Unknown devices joining |
| Differential privacy | DP strategy wrappers or client mods (section 6); `PrivacyAccountant` tracks the privacy budget | Inferring individual data from the model |
| Secure aggregation | `SecAggPlusWorkflow` + `secaggplus_mod` | The server reading any single Pi's update |

`--insecure` (used in the start scripts for now) is for the lab LAN only.

---

## 12. Isolation modes

| Mode | Flag | Meaning |
| --- | --- | --- |
| `subprocess` (default) | `--isolation subprocess` | SuperLink/SuperNode launch apps as child processes on the same machine |
| `process` | `--isolation process` | Apps run in separate, independently managed processes (for example separate containers) |

Default is right for the Pi cluster.

---

## 13. CLI reference

| Command | What it does |
| --- | --- |
| `flwr run . [connection]` | Build the FAB and start a run (add `--stream` to watch logs) |
| `flwr run . pi-cluster --run-config "k=v k2=v2"` | Start a run with settings overridden |
| `flwr ls [connection]` | List runs and their status |
| `flwr log <run-id> [connection]` | Show a run's logs (`--show` to print once) |
| `flwr stop <run-id> [connection]` | Stop a run |
| `flwr supernode register / list / unregister` | Manage authenticated SuperNodes |
| `flwr federation ...` | Manage federations and simulation settings |
| `flwr config list` | List configured SuperLink connections |

---

## 14. How this repo maps onto Flower

| Flower concept | In this repo |
| --- | --- |
| ServerApp | `pifl/server_app.py`: strategy picked from run config, central evaluation, saves JSON results and the final model |
| ClientApp | `pifl/client_app.py`: train and evaluate handlers, per-Pi metrics, FedBN via `context.state` |
| Model, data, training | `pifl/task.py` |
| Run config | `[tool.flwr.app.config]` in `pyproject.toml` |
| Node config | `start_supernode.sh` arguments: partition id, number of partitions, optional CSV path |
| SuperLink | `scripts/start_superlink.sh`, `scripts/systemd/flower-superlink.service` |
| SuperNode | `scripts/start_supernode.sh`, `scripts/systemd/flower-supernode.service` |
| CLI connection | `scripts/flwr_config_example.toml` |

---

## References

- [Flower blog and release notes](https://flower.ai/blog/)
- [Flower 1.26 release](https://flower.ai/blog/2026-02-06-announcing-flower-1.26-release): central `~/.flwr/config.toml`
- [Flower 1.35 release](https://flower.ai/blog/2026-08-25-announcing-flower-1.35-release): privacy accounting for DP strategies
- [Flower: A Friendly Federated Learning Research Framework](https://arxiv.org/abs/2007.14390) (original paper)
