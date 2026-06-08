# QRoute roadmap

Phase 1 (this repo) is a working toy prototype. Phases 2-4 scale it toward the
full-scale design in [design.md](design.md). Effort estimates are rough and assume
one engineer with access to a multi-GPU box; they are planning aids, not promises.

## Phase 1 - toy prototype (done)

3-qubit VQC router, top-2 of 8 experts, classical baseline, Gumbel-softmax top-k,
toy MoE + synthetic dataset, training loop, CLI, tests, design docs. Simulator
only. Outcome: the quantum router trains and matches the classical baseline on the
toy task. See the [README](../README.md) for results.

## Phase 2 - scale the router (est. 2-3 weeks)

- 7-qubit / 128-expert / top-8 router; tune `p` and the entangler pattern.
- Move from `default.qubit` to a faster batched statevector path
  (`lightning.qubit`) for throughput.
- A harder synthetic benchmark where routing quality actually separates good from
  bad routers (so "competitive" becomes measurable, not saturated at 100%).
- Add the MoE load-balancing auxiliary loss.
- Open question: do barren plateaus appear at 7 qubits with global `probs`
  readout, and does local/layerwise training mitigate them?

## Phase 3 - Gemma integration (est. 4-6 weeks)

- Load Gemma 4 26B; identify an MoE layer; implement router distillation
  (Phase A in design.md) against the existing classical router.
- DeepSpeed ZeRO-3 for the backbone; the quantum router as a small trainable
  module evaluated per token.
- Joint fine-tune (Phase B) on a downstream corpus; measure routing agreement,
  task loss, expert load balance, and tokens/sec overhead.
- Open question: can per-token circuit evaluation be made cheap enough that the
  router does not dominate the MoE layer's cost?

## Phase 4 - hardware validation + write-up (est. 2-3 weeks)

- Execute the trained router circuit for a token sample on IBM Heron r2; compare
  hardware top-8 vs simulator top-8 (a reproducibility artifact, not a speed
  claim).
- Ablations: qubit count, layer depth, encoding (with/without data re-uploading).
- Write up: does a quantum router ever beat a classical one on routing quality or
  parameter efficiency? Report honestly either way.

## Cross-cutting open research questions

- Is there any regime where a quantum MoE router improves over a classical one?
  Phase 1 does not answer this; it only shows feasibility.
- What readout is affordable at 128 outcomes on real hardware (full distribution
  vs marginals vs a learned low-rank readout)?
- How does routing stability interact with the stochasticity of shot-based
  readout at inference?
