# Federated Learning on the CLL Edge Cluster

**Proposal** · Gurpreet, Dixon IoT Lab · 19 November 2026

## Summary

Train one shared model across campus edge devices (Raspberry Pis) without moving their data off the device. Each Pi trains on its own data; a server combines the Pis' models into a better global model. Only model weights cross the network.

Proposed path: a one-week proof of concept on the Pis, then a campus traffic predictor built on data the CLL pipeline already produces.

## Why federated learning for CLL

- **Privacy.** Camera and sensor data stays on the node where it is collected.
- **Bandwidth.** A model update is about 0.6 MB per round, instead of a continuous data stream to the HPC.
- **Research value.** Every campus node sees a different place, so the data is naturally uneven (non-IID). That is the central open problem in FL, and real data of this kind is rare.

## Architecture options

| Option | How it works | When to use | Recommendation |
| --- | --- | --- | --- |
| Star | One server (HPC CPU node) coordinates all Pis | Up to a few dozen Pis | Start here; already implemented |
| Hierarchical | Pis in a zone merge first, then the HPC merges the zones | Many Pis across campus | Phase 5, if the cluster grows |
| Peer-to-peer | No server; each Pi averages with its neighbours | Research on serverless FL | Optional research track |

## Project options

| # | Project | What it shows | Data needed | Effort |
| --- | --- | --- | --- | --- |
| 1 | Proof of concept on the Pis | FL beats each Pi training alone | Public dataset (included) | 1 week, code ready |
| 2 | Campus traffic predictor | Each Pi learns its camera location's traffic pattern; combined model predicts busy periods | Vehicle counts from the YOLO + Kafka pipeline | 1 to 2 months |
| 3 | Sensor anomaly detection | Each Pi learns "normal" for its sensor and flags unusual readings | Campus sensor or machine telemetry | 1 month |
| 4 | Vehicle-type classifier | Pis improve a small image model with their own camera crops | Camera image crops | Stretch goal |
| 5 | Method comparison study | Which FL method works best on real campus data | Data from 2 or 3 | Runs alongside 2 or 3; paper candidate |

**Recommendation:** Project 1 now, then Project 2 on the star architecture.

## Plan

| Phase | When | Work | Done when |
| --- | --- | --- | --- |
| 0 | Week 1 | Run the starter project in simulation | FL beats local-only training |
| 1 | Week 2 | Deploy on the Pis, server on the HPC | 20 rounds run unattended, metrics logged per Pi |
| 2 | Weeks 3 to 4 | Uneven-data study: FedAvg vs FedProx vs FedAdam vs FedBN | Comparison table across data splits |
| 3 | Weeks 5 to 7 | Campus traffic predictor on real CLL data | FL clearly beats local-only on real data |
| 4 | Weeks 8 to 9 | TLS and node authentication, differential privacy, Pi-failure tests | Privacy vs accuracy curve; cluster survives a lost Pi |
| 5 | Week 10 on | Hierarchical FL, personalisation, write-up | Report or paper draft for the lab |

## What is ready

- **Starter project** in this repository: Flower 1.44 + PyTorch. It covers eight aggregation strategies, uneven data splits, per-Pi metrics (accuracy, training time, CPU temperature) and setup scripts for the Pis and the server. Tested on 19 Nov 2026 as a simulation and as a multi-node deployment.
- **First result (simulation, 4 clients, very uneven data):** a Pi training alone reached 53% accuracy, federated learning 97%, and a model trained on all data pooled 98.3%. This was an easy public dataset with one seed, so it shows the pipeline works, not a research finding.

## Decisions needed

1. **Goal:** demo, research paper, or a system running on campus?
2. **Data:** which CLL data can we use (camera vehicle counts, sensor telemetry)?
3. **Hardware:** how many Pis (Pi 4 or Pi 5), and one HPC CPU node to host the server.
4. **Timeline** and a review date.
