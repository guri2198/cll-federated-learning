"""Compare runs: global-model accuracy per round, one line per run.

Usage:
    python scripts/plot_results.py ~/pifl-results/*.json --out comparison.png
Also prints a summary table (final / best accuracy, round time, slowest Pi).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path) -> dict:
    d = json.loads(path.read_text())
    central = {int(k): v for k, v in d["central_eval"].items()}
    fed = {int(k): v for k, v in d["federated_eval"].items()}
    train = {int(k): v for k, v in d["train"].items()}
    if central:
        acc = {r: m["central_acc"] for r, m in central.items()}
    else:
        acc = {r: m["eval_acc"] for r, m in fed.items()}
    return {"name": d["run_name"], "acc": acc, "train": train, "wall": d["wall_time_s"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", default="comparison.png")
    args = ap.parse_args()

    runs = [load(f) for f in args.files if f.suffix == ".json"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in runs:
        xs = sorted(r["acc"])
        ax.plot(xs, [r["acc"][x] for x in xs], label=r["name"], linewidth=1.8)
    ax.set_xlabel("Round")
    ax.set_ylabel("Global model accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)

    print(f"{'run':28s} {'final':>7s} {'best':>7s} {'rounds>=90%':>12s} {'slowest Pi s':>13s} {'wall s':>8s}")
    for r in runs:
        accs = [r["acc"][x] for x in sorted(r["acc"])]
        hit = next((x for x in sorted(r["acc"]) if r["acc"][x] >= 0.9), None)
        slow = max((m.get("max_train_time_s", 0) for m in r["train"].values()), default=0)
        print(f"{r['name']:28s} {accs[-1]:7.3f} {max(accs):7.3f} {str(hit or '-'):>12s} {slow:13.2f} {r['wall']:8.1f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
