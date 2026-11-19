"""Model, data and training code shared by the ServerApp and the ClientApp.

Everything ML-specific lives here, so the Flower apps stay small.
Supported datasets (run config key `dataset`):
  digits         sklearn's 8x8 digits, bundled offline. Use for smoke tests.
  fashion-mnist  28x28 grey clothes images, downloaded via Flower Datasets.
  cifar10        32x32 colour images, downloaded via Flower Datasets.
  csv            Your own data. Each Pi reads its own file (node config
                 `data-path`), so the data never leaves the Pi.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class Net(nn.Module):
    """Small CNN (~150k parameters, ~0.6 MB). Fast enough to train on a Pi 4.

    Adaptive pooling lets the same network take 8x8, 28x28 or 32x32 inputs.
    norm="group" (default) uses GroupNorm, which has no running statistics and
    behaves better under non-IID data and server-side optimisers like FedAdam.
    norm="batch" uses BatchNorm, needed for the FedBN experiment.
    Norm layers are named `norm*` so FedBN can recognise them.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10, norm: str = "group") -> None:
        super().__init__()
        make_norm = (lambda c: nn.GroupNorm(8, c)) if norm == "group" else nn.BatchNorm2d
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.norm1 = make_norm(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.norm2 = make_norm(64)
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.max_pool2d(x, 2) if min(x.shape[-2:]) >= 16 else x
        x = F.relu(self.norm2(self.conv2(x)))
        x = self.pool(x).flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@dataclass
class DataSpec:
    in_channels: int
    num_classes: int


DATA_SPECS = {
    "digits": DataSpec(1, 10),
    "fashion-mnist": DataSpec(1, 10),
    "cifar10": DataSpec(3, 10),
    "csv": DataSpec(1, 10),  # override with run config `csv-classes` if needed
}


def build_model(dataset: str, norm: str = "group") -> Net:
    spec = DATA_SPECS[dataset]
    return Net(spec.in_channels, spec.num_classes, norm)


def is_norm_key(key: str) -> bool:
    """True for normalisation-layer parameters and buffers (kept local by FedBN)."""
    return key.startswith("norm")


# --------------------------------------------------------------------------
# Partitioning
# --------------------------------------------------------------------------
def dirichlet_split(labels: np.ndarray, num_parts: int, alpha: float, seed: int = SEED,
                    min_size: int = 10) -> list[np.ndarray]:
    """Split sample indices across clients with a Dirichlet(alpha) label mix.

    Small alpha (0.1) = each client sees only a few classes (very non-IID).
    Large alpha (100) = every client sees every class equally (close to IID).
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    for _ in range(100):  # resample until every client has enough data
        parts: list[list[int]] = [[] for _ in range(num_parts)]
        for c in classes:
            idx = rng.permutation(np.where(labels == c)[0])
            shares = rng.dirichlet([alpha] * num_parts)
            cuts = (np.cumsum(shares) * len(idx)).astype(int)[:-1]
            for p, chunk in enumerate(np.split(idx, cuts)):
                parts[p].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    return [rng.permutation(np.array(p)) for p in parts]


def iid_split(n: int, num_parts: int, seed: int = SEED) -> list[np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, num_parts)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def _digits_arrays() -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import load_digits

    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None, :, :]  # N,1,8,8 in [0,1]
    return x, d.target.astype(np.int64)


def _digits_global_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed 80/20 split: clients share the 80%, the server keeps the 20% as a test set."""
    x, y = _digits_arrays()
    idx = np.random.default_rng(SEED).permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    return x[tr], y[tr], x[te], y[te]


def _loaders_from_arrays(x: np.ndarray, y: np.ndarray, batch_size: int,
                         test_frac: float = 0.2) -> tuple[DataLoader, DataLoader]:
    n = len(y)
    idx = np.random.default_rng(SEED).permutation(n)
    cut = max(1, int((1 - test_frac) * n))
    tr, te = idx[:cut], idx[cut:]
    to_ds = lambda i: TensorDataset(torch.from_numpy(x[i]), torch.from_numpy(y[i]))
    return (DataLoader(to_ds(tr), batch_size=batch_size, shuffle=True),
            DataLoader(to_ds(te), batch_size=batch_size))


_FDS_CACHE = {}

HF_NAMES = {"fashion-mnist": ("zalando-datasets/fashion_mnist", "image"),
            "cifar10": ("uoft-cs/cifar10", "img")}


def _hf_partition(dataset: str, partition_id: int, num_partitions: int,
                  partitioning: str, alpha: float):
    """Load one client's partition with Flower Datasets (needs internet once; cached after)."""
    from flwr_datasets import FederatedDataset
    from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner

    key = (dataset, num_partitions, partitioning, alpha)
    if key not in _FDS_CACHE:
        if partitioning == "dirichlet":
            part = DirichletPartitioner(num_partitions=num_partitions, partition_by="label",
                                        alpha=alpha, min_partition_size=10, seed=SEED)
        else:
            part = IidPartitioner(num_partitions=num_partitions)
        _FDS_CACHE[key] = FederatedDataset(dataset=HF_NAMES[dataset][0],
                                           partitioners={"train": part})
    return _FDS_CACHE[key].load_partition(partition_id)


def _hf_to_arrays(ds, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    img_col = HF_NAMES[dataset][1]
    x = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in ds[img_col]])
    x = x[:, None, :, :] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
    x = (x - 0.5) / 0.5
    return x.astype(np.float32), np.asarray(ds["label"], dtype=np.int64)


def _csv_arrays(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Your own data: a CSV with feature columns and a final `label` column.

    Features are treated as a 1-channel 1xF "image" so the same CNN works.
    Swap in your own model for real sensor or traffic data.
    """
    import pandas as pd

    df = pd.read_csv(path)
    y = df.pop("label").to_numpy(dtype=np.int64)
    x = df.to_numpy(dtype=np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return x[:, None, None, :], y


def load_client_data(dataset: str, partition_id: int, num_partitions: int,
                     partitioning: str = "dirichlet", alpha: float = 0.5,
                     batch_size: int = 32, data_path: str = "") -> tuple[DataLoader, DataLoader]:
    """Return (trainloader, local testloader) for one client."""
    if dataset == "digits":
        x, y, _, _ = _digits_global_split()
        parts = (dirichlet_split(y, num_partitions, alpha) if partitioning == "dirichlet"
                 else iid_split(len(y), num_partitions))
        p = parts[partition_id]
        return _loaders_from_arrays(x[p], y[p], batch_size)
    if dataset in HF_NAMES:
        ds = _hf_partition(dataset, partition_id, num_partitions, partitioning, alpha)
        x, y = _hf_to_arrays(ds, dataset)
        return _loaders_from_arrays(x, y, batch_size)
    if dataset == "csv":
        if not data_path or not os.path.exists(os.path.expanduser(data_path)):
            raise FileNotFoundError(f"Set node config data-path to a CSV on this Pi (got '{data_path}')")
        x, y = _csv_arrays(os.path.expanduser(data_path))
        return _loaders_from_arrays(x, y, batch_size)
    raise ValueError(f"Unknown dataset '{dataset}'")


def load_server_testset(dataset: str, batch_size: int = 128) -> DataLoader | None:
    """Public test set the server uses for centralized evaluation (None for csv)."""
    if dataset == "digits":
        _, _, x, y = _digits_global_split()
    elif dataset in HF_NAMES:
        from datasets import load_dataset

        ds = load_dataset(HF_NAMES[dataset][0], split="test")
        x, y = _hf_to_arrays(ds, dataset)
    else:
        return None
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch_size)


# --------------------------------------------------------------------------
# Train / test
# --------------------------------------------------------------------------
def train(model: Net, trainloader: DataLoader, epochs: int, lr: float,
          proximal_mu: float = 0.0, device: str = "cpu") -> float:
    """Local training. proximal_mu > 0 turns FedAvg into FedProx."""
    model.to(device).train()
    global_params = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    total, n = 0.0, 0
    for _ in range(epochs):
        for xb, yb in trainloader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if proximal_mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (proximal_mu / 2) * prox
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def test(model: Net, loader: DataLoader, device: str = "cpu") -> tuple[float, float]:
    model.to(device).eval()
    loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return loss / max(n, 1), correct / max(n, 1)


# --------------------------------------------------------------------------
# Edge telemetry (works on a Pi, returns -1 elsewhere)
# --------------------------------------------------------------------------
def cpu_temp_c() -> float:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except Exception:
        return -1.0


def state_dict_mb(model: nn.Module) -> float:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1e6


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
