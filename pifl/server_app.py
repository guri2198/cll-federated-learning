"""ServerApp: runs where the SuperLink runs (HPC node or a laptop).

Picks the aggregation strategy from the run config, runs the rounds,
evaluates the global model, and saves metrics + the final model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import (
    DifferentialPrivacyServerSideFixedClipping,
    FedAdam,
    FedAvg,
    FedAvgM,
    FedMedian,
    FedProx,
    FedTrimmedAvg,
    FedYogi,
    Krum,
)

from pifl.task import build_model, load_server_testset, test

app = ServerApp()


# --------------------------------------------------------------------------
# Metric aggregation: weighted means, plus the slowest and hottest Pi,
# plus one value per client so you can spot a bad or slow Pi.
# --------------------------------------------------------------------------
def _aggregate(records: list[RecordDict], weight_key: str) -> MetricRecord:
    rows = [next(iter(r.metric_records.values())) for r in records]
    rows.sort(key=lambda m: int(m["partition_id"]))
    total = sum(float(m[weight_key]) for m in rows)
    out = MetricRecord()
    for key in rows[0].keys():
        if key in (weight_key, "partition_id"):
            continue
        vals = [float(m[key]) for m in rows]
        if key in ("train_time_s", "cpu_temp_c"):
            out[f"max_{key}"] = max(vals)  # the straggler sets the round time
        else:
            out[key] = sum(v * float(m[weight_key]) for v, m in zip(vals, rows)) / total
        out[f"per_client_{key}"] = vals
    out["clients"] = [int(m["partition_id"]) for m in rows]
    return out


def _make_strategy(rc) -> FedAvg:
    name = str(rc["strategy"]).lower()
    common = dict(
        fraction_train=float(rc["fraction-train"]),
        fraction_evaluate=float(rc["fraction-evaluate"]),
        min_train_nodes=int(rc["min-nodes"]),
        min_evaluate_nodes=int(rc["min-nodes"]),
        min_available_nodes=int(rc["min-nodes"]),
        train_metrics_aggr_fn=_aggregate,
        evaluate_metrics_aggr_fn=_aggregate,
    )
    if name == "fedavg":
        s = FedAvg(**common)
    elif name == "fedprox":
        s = FedProx(**common, proximal_mu=float(rc["proximal-mu"]))
    elif name == "fedadam":
        s = FedAdam(**common, eta=float(rc["server-lr"]), eta_l=float(rc["lr"]))
    elif name == "fedyogi":
        s = FedYogi(**common, eta=float(rc["server-lr"]), eta_l=float(rc["lr"]))
    elif name == "fedavgm":
        s = FedAvgM(**common, server_momentum=float(rc["server-momentum"]))
    elif name == "fedmedian":
        s = FedMedian(**common)
    elif name == "fedtrimmedavg":
        s = FedTrimmedAvg(**common, beta=0.2)
    elif name == "krum":
        s = Krum(**common, num_malicious_nodes=1)
    else:
        raise ValueError(f"Unknown strategy '{name}'")

    noise = float(rc["dp-noise"])
    if noise > 0:
        # Central DP: clip each Pi's update, add Gaussian noise to the sum.
        s = DifferentialPrivacyServerSideFixedClipping(
            s, noise_multiplier=noise, clipping_norm=float(rc["dp-clip"]),
            num_sampled_clients=int(rc["min-nodes"]),
        )
    return s


@app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    dataset = str(rc["dataset"])
    model = build_model(dataset, str(rc["norm"]))
    strategy = _make_strategy(rc)

    # Centralized evaluation on a public test set held by the server.
    testloader = load_server_testset(dataset) if bool(rc["central-eval"]) else None

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        if testloader is None:
            return None
        m = build_model(dataset, str(rc["norm"]))
        m.load_state_dict(arrays.to_torch_state_dict())
        loss, acc = test(m, testloader)
        return MetricRecord({"central_loss": loss, "central_acc": acc})

    t0 = time.time()
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=int(rc["num-server-rounds"]),
        train_config=ConfigRecord({"lr": float(rc["lr"])}),
        evaluate_fn=evaluate_fn,
    )
    wall = time.time() - t0

    # ---- Save results -----------------------------------------------------
    out_dir = Path(str(rc["results-dir"])).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = str(rc["run-name"]) or f"{rc['strategy']}-{dataset}-a{rc['dirichlet-alpha']}"
    torch.save(result.arrays.to_torch_state_dict(), out_dir / f"{tag}_model.pt")

    def as_dict(d):
        return {int(k): {kk: (list(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}
                for k, v in d.items()}

    summary = {
        "run_name": tag,
        "config": {k: rc[k] for k in rc},
        "wall_time_s": wall,
        "train": as_dict(result.train_metrics_clientapp),
        "federated_eval": as_dict(result.evaluate_metrics_clientapp),
        "central_eval": as_dict(result.evaluate_metrics_serverapp),
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"[pifl] saved {out_dir / (tag + '.json')} and model ({wall:.1f}s total)")
