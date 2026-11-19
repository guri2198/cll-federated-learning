"""The two baselines every FL result needs.

  pooled      : one model trained on everyone's data together (upper bound,
                what you'd get if privacy didn't matter)
  local-only  : each client trains alone on its own data (lower bound,
                what you'd get without collaborating)

FL is worth it when it clearly beats local-only and gets close to pooled.
Both are scored on the same server test set the FL runs use.

Usage:
    python scripts/baselines.py --dataset digits --num-partitions 4 --alpha 0.1 --epochs 60
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from pifl.task import build_model, load_client_data, load_server_testset, test, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits")
    ap.add_argument("--num-partitions", type=int, default=4)
    ap.add_argument("--partitioning", default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=60, help="match rounds x local-epochs of the FL run")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--out", default="~/pifl-results/baselines.json")
    a = ap.parse_args()
    torch.manual_seed(0)

    testloader = load_server_testset(a.dataset)
    loaders = [load_client_data(a.dataset, p, a.num_partitions, a.partitioning, a.alpha)[0]
               for p in range(a.num_partitions)]

    # Pooled (centralised) model
    pooled = DataLoader(ConcatDataset([l.dataset for l in loaders]), batch_size=32, shuffle=True)
    m = build_model(a.dataset)
    train(m, pooled, epochs=a.epochs, lr=a.lr)
    _, pooled_acc = test(m, testloader)

    # Local-only models
    local = []
    for p, loader in enumerate(loaders):
        m = build_model(a.dataset)
        train(m, loader, epochs=a.epochs, lr=a.lr)
        _, acc = test(m, testloader)
        labels = np.concatenate([y.numpy() for _, y in loader])
        local.append({"client": p, "examples": len(labels), "classes_seen": int(len(np.unique(labels))),
                      "test_acc": acc})

    res = {"pooled_acc": pooled_acc, "local_only": local,
           "local_only_mean_acc": float(np.mean([c["test_acc"] for c in local])), "args": vars(a)}
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"pooled acc       : {pooled_acc:.3f}")
    for c in local:
        print(f"local-only pi-{c['client']}  : {c['test_acc']:.3f}  ({c['examples']} examples, {c['classes_seen']} classes)")
    print(f"local-only mean  : {res['local_only_mean_acc']:.3f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
