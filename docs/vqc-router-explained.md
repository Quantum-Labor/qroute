# The VQC router, explained

This document explains the toy quantum router in `qroute/router/quantum.py`: how a
3-qubit circuit produces routing scores for 8 experts, and how it trains.

## From qubits to experts

A register of `n` qubits has `2^n` computational basis states. If we measure the
full probability distribution over those states, we get `2^n` numbers that sum to
1 -- one per basis state. We read each basis state as one expert, so `n` qubits
score `2^n` experts. The toy uses `n = 3`, giving exactly 8 experts; the
full-scale design uses `n = 7` for 128 experts.

This is the structural appeal of a quantum router: the number of experts it scores
grows exponentially in the qubit count, while the variational parameter count
grows only with the number of circuit layers.

## The circuit

For a token embedding `x`:

1. **Encode.** A learned linear map sends `x` to `2n` angles. Per qubit `i`:
   `RY(angle_i)` then `RZ(angle_{n+i})`. This is the only data-dependent part.
2. **Variational layers.** `p` layers (toy: `p = 2`), each:
   - `RY(w)` and `RZ(w)` on every qubit (the trainable weights), then
   - a CNOT ring `(0->1->...->n-1->0)` to entangle.
   The trainable weight tensor has shape `(p, n, 2)` -> `p * n * 2 = 12` params.
3. **Measure.** `qml.probs` over all `n` qubits -> a length-`2^n` routing
   distribution.

The circuit is a PennyLane QNode on `default.qubit` with `diff_method="backprop"`,
wrapped in a `torch.nn.Module` so the encoder, the variational weights, and the
downstream experts all train together with one PyTorch optimizer. Batches are
handled by PennyLane parameter broadcasting (the angles carry the batch dim).

## Differentiable top-k

The router gives 8 scores; the MoE uses only the top-2. Hard top-k is not
differentiable, so during training we relax it with Gumbel-softmax
(`qroute/training/gumbel.py`): add Gumbel noise to the routing logits and take `k`
rounds of temperature-softened softmax, softly suppressing already-chosen experts
between rounds. The result is a smooth weighting that concentrates on ~`k`
experts and passes gradients to the router. At inference we switch to a hard
top-k (the `k` highest scores, renormalised); an optional straight-through mode
keeps the forward pass sparse while still using soft gradients.

References: Jang et al. 2017 (Categorical Reparameterization with Gumbel-Softmax);
Maddison et al. 2017 (The Concrete Distribution).

## Training the toy

The toy task is 8 Gaussian clusters in `token_dim` space; the label is the cluster
id. The MoE output is the routing-weighted sum of the selected experts' class
logits, trained with cross-entropy. Router and experts learn jointly. A working
router learns to send each cluster's tokens to experts that classify that cluster
correctly. See [benchmarks/toy_moe_results.md](../benchmarks/toy_moe_results.md)
for the measured numbers.

## What this does and does not show

It shows that a quantum router is **trainable** and **integrable**: it learns the
toy task to the same accuracy as a classical MLP router and drops into a standard
MoE via the same interface. It does **not** show any quantum advantage -- the toy
task is easy, the circuit is simulated, and the classical baseline is equally
good. The advantage question is deferred to the full-scale study (see
[design.md](design.md) and [roadmap.md](roadmap.md)).
