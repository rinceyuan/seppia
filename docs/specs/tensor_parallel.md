# Tensor parallel decode over peer-linked GPUs (TP2)

Status: on `feat/tp2-nvlink`, Waves A-C landed: `seppia serve MODEL.gguf --device 2 --tp-peers 3`
runs Qwen4 TP2. Without a drafter, 2x RTX A6000 NV4 decode 202 tok/s vs 172 tok/s on one card,
with every fused out-proj/MoE write path still disabled under TP. Fusions (D) are next.

Heretic Q4_K_M, hybrid drafter, ctx 1M, seal4 KV, decode tok/s (one card -> TP2):

| workload | 1 GPU | TP2 | | workload | 1 GPU | TP2 |
|---|---|---|---|---|---|---|
| code | 365 | 415 | | short bs1 | 403 | 440 |
| refactor | 312 | 401 | | short bs4 (agg) | 427 | 426 |
| math-think | 494 | 602 | | short bs8 (agg) | 529 | 603 |
| zh-knowledge | 283 | 327 | | 100k T0 | 299 | 345 |
| zh-creative | 146 | 171 | | 300k T0 | 291 | 325 |
| en-prose | 187 | 211 | | 460k T0 | 275 | 324 |

## Runtime (Wave C)

- `TpRuntime` (models/qwen4/tp_runtime) is the `ModelRuntime` the engine sees. It owns one
  `Qwen4Runtime` per rank (rank 0 on the caller's thread, peers on `TpWorker` threads with their
  device set), the `PeerGroup`, and forwards every state-changing call to all ranks (SPMD).
  Queries and results come from rank 0; peer logits buffers are aliased to rank 0's.
- Ranks load their shard (`RuntimeConfig::tp_rank/tp_ranks`, `tp_local_config`), so kernels run
  on local head counts unchanged. Routed experts stay resident; `tp_mask_experts` drops
  non-local picks after the router (EP), and prefill MoE runs routed experts on rank 0 only.
- Two all-reduces per layer: the mixer out-proj output (bf16, in place) and the MoE block partial
  `routed + sigmoid(gate) * shared` (`tp_moe_partial`, f32 in, bf16 out) before
  `hc_post_combine`. Paths that write `hc_state` inside the out-proj or MoE kernels are off.
- Host determinism: `TpAgree` carries rank 0's host decisions (cancel, `on_tokens` and hook
  results, sampler seed, draft-cost timings) to peers in program order, so ranks issue the same
  collectives. Peers get their own drafter replica (`ModelRuntime::bind_peer_drafter`).
- Drafter lockstep: the engine drives drafter slot state (`reset_slot`, `retain_slot_prefix`,
  `observe_slot(s)`, batch proposals, checkpoints) outside the runtime, so it drives a
  `TpDrafter` tee (`ModelRuntime::wrap_peer_drafters`) that replays each such call on every peer
  replica; the runtime unwraps it back to the lead drafter. Calls made inside a rank 0 callback
  (`on_tokens`, round hooks) are queued and replayed at the same callback point, together with
  the callback's return value (peers short-circuit identically) and a hash of the tokens it saw.
  A hash mismatch means the ranks' token streams diverged; the process aborts rather than feed
  mismatched partial sums into later collectives.
- Batch speculative verify: peers never read the lead's draft buffers over P2P (doing so faulted
  with an illegal address on A6000 NV4). The tee registers each peer's
  `BatchProposeHandle` buffers as aliases of the lead's, and `step_batch` hands every rank a
  `BatchRequest` whose `dev_drafts` point at its own drafter.
- Token constraints (grammar, thinking budget) are one stateful host object per request; only
  rank 0 touches it. Peers get a follower that replays rank 0's query results (including
  bitmasks) from `TpAgree` and ignores mutations.
- Ranks must be on different GPUs: on one GPU a spinning collective can starve the peer's
  persistent kernels.

## Goal

Run one Qwen4 model on two peer-linked GPUs (NVLink or P2P PCIe) in one process, so each
decode round reads half of the weight bytes per GPU. Target on 2x RTX A6000 (NV4 NVLink):
1.25-1.35x single-stream decode and 1.7-1.9x prefill over one GPU, with per-GPU weights
and KV halved. The design follows the multi-GPU layout of QEngine (bpx03/QEngine, MIT):
expert parallel routed experts, head parallel GDN/QSA, replicated hyper-connections, and a
low-latency all-reduce that lives inside CUDA graphs. No QEngine source is copied.

## Sharding (Qwen4-35B-A3B)

| Tensor group | Split | Notes |
| --- | --- | --- |
| Routed experts (256) | Expert parallel: rank r owns experts `e % ranks == r` | Router runs on every rank; non-owned slots contribute zero |
| Shared expert | Column split of gate/up, row split of down | Partial sum joins the MoE partial |
| GDN (30 layers) | Head split of q/k/v/z/b/a projections, conv1d channels and recurrent state | Out-proj row split -> partial |
| Full attention (10 layers) | KV-head split (2 kv heads -> 1 per rank), q heads follow | SealKV pages are per-rank and halve |
| QSA indexer | Replicated | Small, avoids a top-k exchange |
| Hyper-connections, norms, router | Replicated | Every rank holds the full `hc_state` |
| PLE table and conv | Replicated (host table is shared) | |
| lm_head | Vocab split; local top-64 + all-gather merge | Spec verify keeps its candidate list |
| Embedding | Replicated | |

Every layer emits two partials (mixer out-proj and MoE+shared) that are summed with one
all-reduce each before `hc_post_combine`. 40 layers -> 80 all-reduces per forward.

## Communication layer (Wave A, landed)

`kernels/comm/all_reduce.{h,cu}` and `gpu/peer_group.{h,cpp}`.

- `gpu::PeerGroup` owns the group: it enables peer access for every ordered pair, allocates each
  rank's receive buffer `[slots][ranks][slot_words]` and two device counters (`seq`, `arrive`),
  and hands out one POD `kernels::comm::RankView` per rank with peer pointers.
- `kernels::comm::all_reduce` is one kernel per rank, no host sync, graph capturable.
  Each 8-byte LL word carries three bf16 values and a 16-bit tag, so a single aligned store
  publishes data and readiness together (8-byte stores are not torn over NVLink or PCIe).
  Senders push their words into every peer's receive slot; receivers poll their own memory,
  sum the ranks in fixed order 0..n-1 in fp32 and clear the word after reading.
- The tag is `seq | 0x8000` with `seq` the rank's collective counter, advanced by the last
  block of each collective. A slot is reused every 4 collectives; a rank can run at most one
  collective ahead of its peers, so 4 slots never overwrite unread data.
- Fixed-order summation makes every rank's result bit-identical, which keeps replicated
  state (`hc_state`, router decisions, sampling) in lockstep without a broadcast.
- Inputs may be bf16 or fp32 (rounded to bf16 before the exchange); outputs are bf16 and/or
  fp32. Sizes above one slot are split into consecutive collectives by the host wrapper.
- A spin that exceeds `timeout_ns` traps instead of hanging, which surfaces a rank mismatch.

Gate: L0 test `kernels_comm_all_reduce` checks exact sums, rank bit-identity, chunking,
mixed sizes back to back and graph replay; it prints in-graph latency for 1/4/16 rows of
2048 values. 2x RTX A6000 NV4: 3.17 / 3.56 / 5.09 us per collective against a 2.45 us
one-rank kernel floor.

## Shard planner (Wave B, landed)

`models/qwen4/tp_plan.{h,cpp}` (pure host): `plan_tp_shard()` returns, per rank, the global
row/column spans of every split tensor in local order. Under the GGUF tiled GDN head map
(v head j -> k head j % K) rank r keeps k heads `[rK/R, (r+1)K/R)` and v heads in `V/K` runs,
which keeps the tiled map on local dims; grouped maps keep one contiguous run. Gated attention
stores q and gate interleaved per head (`2 * head_dim` rows), so q heads stay contiguous.
`tp_unsupported_reason()` rejects TP3/TP4 for Qwen4 (2 kv heads) and column cuts that miss a
quant block boundary.

Loading plan: on 48 GB cards the Q4_K_M GPU weights (~21 GB) fit per rank, so the first cut
loads full tensors per rank and derives the local tensors from them. Single contiguous row
spans become `weights::slice_rows()` views; multi-span rows (GDN q/k/v/z picks) and column
cuts (`ssm_out`, `attn_output`, `ffn_down_shexp`) are gathered into new row-major buffers
before any `s8tc` repack. Routed experts stay resident and EP is a routing mask. Physical
sharding (halving per-rank weight VRAM for longer context) follows once the runtime works.

## Waves

- A. Comm layer (landed).
- B. Shard planner (landed); weight gather of multi-span rows and column cuts, per-rank
  `ModelConfig`, per-rank memory plan and qcache key, `--tp N --devices a,b` options.
- C. Runtime: per-rank state and graphs, all-reduce at the two insertion points of
  `run_layer`, fused paths that write `hc_state` directly disabled under TP, vocab-parallel
  head, paired graph launch, `seppia validate` parity with TP1.
- D. Fusions: all-reduce fused into `hc_post_combine` and the next norm, TP drafter, lm_head
  top-k rewrite, idle-gap reduction.
