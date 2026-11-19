"""ClientApp: runs on every Raspberry Pi (one SuperNode per Pi).

Each round the Pi receives the global model, trains on its own data,
and sends back new weights plus a few metrics. Raw data never leaves.
"""

from __future__ import annotations

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pifl.task import (
    Timer,
    build_model,
    cpu_temp_c,
    is_norm_key,
    load_client_data,
    state_dict_mb,
    test,
    train as train_fn,
)

app = ClientApp()

# Pis have 4 cores. Leave one free for the OS and the SuperNode itself.
torch.set_num_threads(3)


def _setup(msg: Message, context: Context):
    """Build the model with the global weights and load this Pi's data."""
    rc, nc = context.run_config, context.node_config
    dataset = str(rc["dataset"])
    model = build_model(dataset, str(rc["norm"]))
    global_sd = msg.content["arrays"].to_torch_state_dict()

    # FedBN: keep this Pi's own normalisation layers instead of the global ones.
    if bool(rc["fedbn"]) and "local-bn" in context.state:
        local_bn = context.state["local-bn"].to_torch_state_dict()
        global_sd.update({k: v for k, v in local_bn.items() if is_norm_key(k)})
    model.load_state_dict(global_sd)

    trainloader, testloader = load_client_data(
        dataset=dataset,
        partition_id=int(nc["partition-id"]),
        num_partitions=int(nc["num-partitions"]),
        partitioning=str(rc["partitioning"]),
        alpha=float(rc["dirichlet-alpha"]),
        batch_size=int(rc["batch-size"]),
        data_path=str(nc.get("data-path", "")),
    )
    return model, trainloader, testloader


@app.train()
def train(msg: Message, context: Context) -> Message:
    model, trainloader, _ = _setup(msg, context)
    cfg = msg.content["config"]
    mu = float(cfg["proximal-mu"]) if "proximal-mu" in cfg else 0.0

    with Timer() as t:
        loss = train_fn(
            model,
            trainloader,
            epochs=int(context.run_config["local-epochs"]),
            lr=float(cfg["lr"]),
            proximal_mu=mu,
        )

    if bool(context.run_config["fedbn"]):
        sd = model.state_dict()
        context.state["local-bn"] = ArrayRecord({k: v for k, v in sd.items() if is_norm_key(k)})

    metrics = MetricRecord({
        "train_loss": loss,
        "train_time_s": t.seconds,
        "cpu_temp_c": cpu_temp_c(),
        "update_mb": state_dict_mb(model),
        "partition_id": int(context.node_config["partition-id"]),
        "num-examples": len(trainloader.dataset),
    })
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Federated evaluation: test the global model on this Pi's local test split."""
    model, _, testloader = _setup(msg, context)
    loss, acc = test(model, testloader)
    metrics = MetricRecord({
        "eval_loss": loss,
        "eval_acc": acc,
        "partition_id": int(context.node_config["partition-id"]),
        "num-examples": len(testloader.dataset),
    })
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
