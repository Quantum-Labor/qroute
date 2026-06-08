# Changelog

All notable changes to QRoute are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
semantic versioning.

## [0.1.0] - Unreleased

First prototype. A variational quantum circuit (VQC) Mixture-of-Experts router,
demonstrated on a toy MoE on the PennyLane simulator, with a classical MLP
baseline and a publishable full-scale (128-expert) design.

- `qroute.router` - VQC router (3 qubits, top-2 of 8 experts), classical MLP
  baseline, and a learned token-to-angle encoding.
- `qroute.training` - differentiable top-k (Gumbel-softmax), a toy MoE model
  with a synthetic clustered dataset, and a training loop.
- `scripts/train_toy.py` - trains either router and writes results.
- `docs/design.md` - the full-scale 7-qubit / 128-expert / Gemma plan.
