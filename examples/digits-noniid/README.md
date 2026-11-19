# Example results: digits, 4 clients, Dirichlet alpha 0.1

Simulation run on 19 Nov 2026 (x86 CPU, Flower 1.44, PyTorch 2.15): 30 rounds, 2 local epochs, the bundled CNN. Accuracy is the global model on the server's held-out test set.

| Run | Data split | Accuracy after 5 rounds | Rounds to reach 90% | Accuracy after 30 rounds |
| --- | --- | --- | --- | --- |
| FedAvg | IID | 93.1% | 2 | 96.9% |
| FedAvg | Non-IID | 79.7% | 12 | 97.2% |
| FedAvgM (momentum 0.9) | Non-IID | 85.3% | 6 | 95.8% |
| FedProx (mu 0.1) | Non-IID | 86.7% | 8 | 96.7% |
| FedAdam (server lr 0.01) | Non-IID | 77.2% | 8 | 96.7% |

Baselines (`scripts/baselines.py`, 60 epochs): one model on all data pooled 98.3%; each client training alone 53.1% on average.

One seed on an easy dataset: a pipeline check, not a finding.

Reproduce:

```bash
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
BASE="dataset='digits' min-nodes=4 num-server-rounds=30 local-epochs=2"
flwr run . --stream --federation-config "num-supernodes=4" --run-config "$BASE partitioning='iid' run-name='iid-fedavg'"
flwr run . --stream --federation-config "num-supernodes=4" --run-config "$BASE dirichlet-alpha=0.1 run-name='noniid-fedavg'"
flwr run . --stream --federation-config "num-supernodes=4" --run-config "$BASE dirichlet-alpha=0.1 strategy='fedprox' proximal-mu=0.1 run-name='noniid-fedprox'"
flwr run . --stream --federation-config "num-supernodes=4" --run-config "$BASE dirichlet-alpha=0.1 strategy='fedadam' server-lr=0.01 run-name='noniid-fedadam'"
flwr run . --stream --federation-config "num-supernodes=4" --run-config "$BASE dirichlet-alpha=0.1 strategy='fedavgm' server-momentum=0.9 run-name='noniid-fedavgm'"
python scripts/baselines.py --dataset digits --num-partitions 4 --alpha 0.1 --epochs 60
python scripts/plot_results.py ~/pifl-results/*fed*.json --out comparison.png
```
