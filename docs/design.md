# QRoute full-scale design: a 7-qubit router for 128-expert Gemma 4

This is the design for the full-scale quantum MoE router that Phase 1 prototypes
at toy scale. It is a **plan**: the toy router in this repo runs; the Gemma
integration described here is **not yet implemented** (see the last section).

## Target

Replace (or shadow) the classical top-k router in a 128-expert Mixture-of-Experts
layer of Gemma 4 26B with a variational quantum circuit that selects the top-8
experts per token.

| Quantity | Toy (Phase 1, shipped) | Full scale (this design) |
| --- | --- | --- |
| Experts | 8 | 128 |
| Qubits | 3 | 7 (`2^7 = 128`) |
| Top-k | 2 | 8 |
| Encoding | linear `token_dim -> 6` angles | linear `d_model -> 14` angles (+ optional re-uploading) |
| Variational params | 12 (`p=2`) | ~`p * 7 * 2` plus entanglers; `p` tuned (start `p=4`) |
| Readout | `probs` over 3 qubits | `probs` over 7 qubits = 128 expert scores |
| Backend | `default.qubit` | simulator for training; IBM Heron for inference-time validation |

## Why one-hot-by-basis-state scales

`n` qubits produce `2^n` basis states. Measuring the full probability vector
yields one score per basis state, i.e. one score per expert, with only `n` qubits:
7 qubits for 128 experts. The router circuit depth grows with the number of
variational layers and the entangler pattern, not with the number of experts, so
the *parameter count* stays tiny relative to a classical `d_model x 128` router.
This is the structural reason the quantum router is interesting at MoE scale.

The cost moves to **readout**: a full 128-outcome probability vector needs either
exact statevector access (simulator) or enough shots to estimate 128 probabilities
on hardware. The training/inference split below addresses this.

## Architecture

1. **Encoding.** Project the token's `d_model` hidden state to `2 * 7 = 14`
   angles with a learned linear map (optionally with data re-uploading across
   layers for expressivity). RY/RZ per qubit.
2. **Ansatz.** `p` hardware-efficient layers: per-qubit RY/RZ plus a CNOT (or
   IsingZZ) entangler ring/all-to-all. Start `p=4`; tune against validation loss.
3. **Routing scores.** `qml.probs` over all 7 qubits -> 128-dim distribution.
4. **Top-8 selection.** Gumbel-softmax top-k during training (as in Phase 1),
   hard top-8 at inference; combine the selected experts' outputs weighted by the
   (renormalised) routing scores.
5. **Load balancing.** Add the standard MoE auxiliary load-balancing loss so the
   quantum router does not collapse onto a few experts.

## Training plan (DeepSpeed scale)

- **Phase A - frozen-backbone router distillation.** Freeze Gemma's experts and
  attention; train only the quantum router (+ encoding) to match the classical
  router's expert choices (KL on routing distributions). Cheap, isolates the
  router question.
- **Phase B - joint fine-tune.** Unfreeze experts; train router + experts on a
  downstream corpus with the language-model loss + load-balancing loss.
- **Infrastructure.** DeepSpeed ZeRO-3 for the 26B backbone across multiple GPUs;
  the quantum router is a small module evaluated per token. The simulator
  evaluation of a 7-qubit circuit per token is the throughput bottleneck and must
  be batched (parameter broadcasting) and ideally compiled (lightning.qubit or a
  custom batched statevector kernel).
- **Metrics.** Routing agreement vs the classical router, downstream task loss,
  expert load balance, tokens/sec overhead.

## IBM hardware plan (inference-time validation)

Training stays on the simulator. For a reproducibility artifact (mirroring
QVerify's hardware run), execute the trained router circuit for a sample of tokens
on an IBM Heron r2 device: transpile the 7-qubit ansatz, run with ~4096 shots,
estimate the 128-expert distribution, and compare the hardware top-8 against the
simulator top-8. This validates that the learned circuit is hardware-executable,
not that hardware is faster.

## Open problems

- **Readout cost.** 128-outcome estimation from shots is expensive; investigate
  measuring only marginals or a learned low-rank readout.
- **Barren plateaus.** 7 qubits with deep `p` and global readout risks vanishing
  gradients; mitigate with shallow `p`, local cost terms, or layerwise training.
- **Throughput.** Per-token circuit evaluation must not dominate the MoE layer's
  cost; batching and a fast statevector path are prerequisites.
- **Does it help?** The honest open question: is there any regime where a quantum
  router improves routing quality or parameter efficiency over a classical one?
  Phase 1 shows feasibility; it does not answer this.

## Not yet implemented

Everything in this document beyond the toy prototype is a plan. Specifically, the
following do **not** exist in this repo and are deferred to later phases (see
[roadmap.md](roadmap.md)):

- loading or modifying a real Gemma 4 model;
- a 7-qubit / 128-expert router (only the 3-qubit / 8-expert toy runs);
- DeepSpeed / multi-GPU training;
- any IBM hardware execution;
- the load-balancing loss and data re-uploading.
