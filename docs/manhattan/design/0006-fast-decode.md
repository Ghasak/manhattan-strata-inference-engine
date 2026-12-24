# 0006 — decode-fast: device MoE dispatch + async GPU boundary hand-off (`--decode-fast 0|1`)

Ticket DEC-01 (Odysseus), 2026-12-24. Applies on top of `0001` + `0002` + `0004` + `0005` + `0005b` + `0005c`
(`patch -p1 --fuzz=0`, see §7). Built as **build-013** (§8). Flag: `--decode-fast 1` (default auto) / `--decode-fast 0`.

## 0. Verdict (short)

`--decode-fast 1` (build-013, default auto) does what it was designed to do and nothing more:

- **Host syncs per decode step: gone** (nsys, build-013 vs build-012b): `cudaEventSynchronize` 28–30 → **0**,
  `cudaStreamSynchronize` 6–8 → 1 (MTP off, 3 µs) / 2.8 (MTP-on), blocking `cudaMemcpy` 5 → **0**, small router D2H +
  packet H2D copies 28–44 → 0 (total memcpy 14–18 D2H + 34–38 H2D → 6–8 + 6–8 per step); kernel launches 324–430 → 233–348;
  the 32 GDP block graphs now include the experts + up_proj + wide write.
- **TGS gain: −2.0 % to −4.0 % per step on MTP-off T=1 decode** (CLI: 63.58 → 64.87 tok/s greedy, 62.97 → 65.63 tok/s
  temp 1.0; nsys 17.32 → 16.87 ms/step), **flat on the MTP depth 2/3 verify path** (−0.6 % … +2.4 %, run-to-run ±2–3 %):
  the decode is GPU-bound (per step GPU work 16.29 ms b12 vs 16.30 ms b13), and at T = 3 the `ev_router` wait was already
  hidden behind the larger block work, so only the exposed part was saved.
- **Correctness:** `--decode-fast 0` keeps the build-012 code path (defaults false). Greedy 200-token outputs are
  run-to-run nondeterministic in BOTH modes (engine atomicAdd near-ties: fast=0 ×3 gave 3 different texts; fast=0 run 1
  == fast=1 run 1); Paris ✓ both modes. No MTP-acceptance loss attributable to the flag (temp 1.0 acceptance is
  token-stream-dependent, 46–56 % here; greedy acceptance varies 45–55 % run to run in both modes).
- **Next bottleneck:** GPU per-block time at T=1 (~0.5 ms per GDP block of ~20 short kernels, lm_head 0.99 ms/token, 40
  blocks in a serial 6-stage chain, stages balanced ±3 %); MTP-on: the T=3 verify pass (~28 ms of the 30 ms step) + 2
  draft steps + 1 MiB spec-verify D2H/CPU sampling tail. Needs faster per-block kernels (P100 dense K-quant / MXFP4
  expert kernels or V100 TC for them), not host-side work.

## 1. Host syncs in one decode step (0001+0002+0004+0005 tree = build-012)

Line numbers are the 0005b tree (`engine/src/nemochonk/nc_engine.cu`, md5 `16ecfa10…`). A host "blocking point" is a call
that waits for the GPU (or copies synchronously) before the next host-side work can be enqueued.

### 1.1 Per MoE block (`sync_and_dispatch_moe`, called from `forward_input_impl` serial loop and `run_mtp_batch`)

| line | call | when | count per decode step (MTP depth 2, temp 1.0) |
| --- | --- | --- | --- |
| 2547 / 2556 | `queue_moe_router`: `cudaMemcpyAsync(h_router_d2h ← d_router_d2h)` (T ≤ 6: top-k ids + weights + latent f32) and `cudaEventRecord(ev_router)` (external node while `capturing`) | every MoE block in a decode / verify forward | 28 (verify T = 3) + 1 (MTP draft layer per draft step, `run_mtp_batch` :3251) × 2 drafts + 1 (catch-up `run_mtp_step` :5767 when all drafts accepted) = 30–31 |
| **2582** | **`cudaEventSynchronize(g.ev_router)`** at the top of `sync_and_dispatch_moe` — the host reads `h_tids/h_twts/h_latf` (:2605-2609), builds the task or group packet (:2634-2716 / :2736-2904), and H2Ds it (:2706 / :2895) | every MoE block; for T = 1 with the task-packet ring, for T > 1 with the group-packet ring | **28 in the verify forward** (all 28 trunk MoE blocks) + 1 per MTP draft step + 1 in the catch-up step |
| 2721 | `cudaEventSynchronize(g.ev_h2d_groups)` | grouped path only when the group packet ring cannot be used (T > 6, or T·K > 64) — not hit in decode / verify (T ≤ 6, T·K ≤ 60 uses `h_group_pkt`) | 0 here; **every MoE block in prefill** (`can_grp_pkt` false for T > 6) |
| 3024 | `cudaEventSynchronize(g.cpu_ring_ev[cslot])` | cold host-RAM experts only (0 here: 14848/14848 VRAM) | 0 |
| 2706 | `cudaMemcpyAsync(d_task_pkt ← h_task_pkt)` (640 B) / 2895 `d_group_pkt` (T ≤ 6: up to 60 tasks ≈ 2 KB) | every MoE block in decode | async H2D, host-cost only (latency on the stream before the expert kernel) |
| 2508 | `cudaEventQuery(m.promo_ev)` | every MoE block (LRU promotion poll; no-op when `pinned_mxfp4_no_host`) | non-blocking |

### 1.2 Per GPU boundary (`forward_input_impl` serial loop, `gi > 0`)

| line | call | when | count per decode step |
| --- | --- | --- | --- |
| **5013** | `cudaStreamSynchronize(gprev.stream)` | P2P branch (`p2p_pair[gi]`) — inactive on CT104 (P2P=0, 0004) | 0 |
| **5018** | **`cudaStreamSynchronize(gprev.stream)`** | bridge branch, every boundary | **5** (verify) |
| **5019** | **`cudaMemcpy(h_streams_bridge ← gprev.d_streams, chunk·R·H·4 B)` (blocking D2H)** | bridge branch, every boundary | **5** (verify); 36 KB for T = 1, 108 KB for T = 3 |
| 5021 | `cudaMemcpyAsync(g.d_streams ← h_streams_bridge, H2D)` | bridge branch, every boundary | 5 (async) |
| 5006 | `cudaSetDevice(g.dev_id)` | every GPU of the loop | 6 (plus 5 device switches inside the boundaries) |

### 1.3 Per step tail: head + sampling

| line | call | when | count |
| --- | --- | --- | --- |
| 5153 | `nc_linear_f32(gl…, output_w, d_logits, 1 or Vlen rows)` (lm_head, 262,144 × 3,072 K-quant on the last GPU) | last chunk | 1 (trunk) + 1 (verify) |
| 5161 | `cudaStreamSynchronize(gl.stream)` (need_full_logits, host logits) | `forward_and_sample` temp > 0 | 1 (MTP off) |
| 5173 | `cudaMemcpyAsync(argmax_id → host)` + `cudaStreamSynchronize(gl.stream)` | greedy decode (`forward_tokens(..., out_greedy_id)`) | 1 (MTP off greedy) |
| 5175 | `cudaStreamSynchronize(gl.stream)` (`!defer_final_sync`) | verify pass sets `defer_final_sync` → skipped | 0 in verify |
| 4837 / 4847 / 4855 / 4861 | `forward_and_sample` temp > 0: GPU gumbel (`nc_sample_gumbel_f32`, top_p ≥ 1) or `nc_filter_logits_f32` + 2 D2H + syncs | MTP off temp > 0 | 3 (top_p 0.95) |
| 5607 | draft loop: `nc_argmax_f32` + `cudaMemcpyAsync(pred → host)` + **`cudaStreamSynchronize(gl.stream)`** | per MTP draft token (the draft token is the next `tok_id`, dequantized on the CPU in `stage_token_embeddings` :1210) | 2 (depth 2) |
| 5646 | verify head (greedy): `nc_argmax_f32` × Vlen + one D2H of Vlen ids + **`cudaStreamSynchronize(gl.stream)`** | greedy verify | 1 |
| 5667-5670 | verify head (temp > 0): `target_logits(i)` = 1 MiB D2H + **`cudaStreamSynchronize(gl.stream)` per row** (`nc_spec_verify_drafts` in `nc_sampling.hpp`), then CPU `nc_sampling_dist` over 262,144 logits per row | temp > 0 verify | up to Vlen (= 3) syncs + 3 MiB D2H + 3 × CPU 262k-logit sort |

### 1.4 Per step totals (MEASURED structure; count = calls into the blocking API)

| path | ev_router syncs (2582) | boundary stream syncs (5018) | blocking D2H (5019) | other stream syncs | host blocking points |
| --- | --- | --- | --- | --- | --- |
| MTP off, greedy (`forward_tokens` T = 1) | 28 | 5 | 5 | 1 (5173) | 39 |
| MTP off, temp 1.0 (`forward_and_sample`) | 28 | 5 | 5 | 1 (5161) + 2–3 (4837/4847/4855/4861) | 40–41 |
| MTP depth 2, greedy (`step_mtp_greedy` → `step_mtp_impl` :5525) | 2 (drafts) + 28 (verify) + 0–1 (catch-up) | 5 | 5 | 2 (draft 5607) + 1 (5646) | 42–43 |
| MTP depth 2, temp 1.0 (`step_mtp_sample`) | same 30–31 | 5 | 5 | 2 (draft 5607) + 1–3 (target_logits 5670) | 43–45 |

So one decode step makes ~30–31 host waits on `ev_router` + 5 stream syncs + 5 blocking D2H copies (+ 3–6 more stream
syncs at the head / draft loop). Every `ev_router` wait sits between the router+down_proj of a MoE block and its routed
expert kernels; a CUDA graph cannot span it (`--cuda-graph` only captures the GDP block's pre-dispatch segment up to the
external `ev_router` record, `run_segment` :699-731 and :5083-5090).

**Other host work in the step (not GPU waits):** `stage_token_embeddings` (:1210) dequantizes 3,072 embedding values on
the CPU per draft token; `prefix_kv.on_trunk_write` (:4966); the group-bucket build for T > 1 (:2736-2762); the head
`nc_linear_f32` for 1 or Vlen rows is one K-quant GEMV kernel on the last GPU.

## 2. Design (what 0006 changes)

`--decode-fast` (opts `decode_fast`: -1 auto → on when supported, 0 off, 1 require). Resolved in `load()`: on iff
`!peer`, `!elastic`, `K ≤ 16`, `6·K ≤ 64` and **every MoE layer (28 trunk + MTP) is fully VRAM-resident with a fixed
slot map** (`pinned_mxfp4_no_host && vram_slots ≥ E`, 14848/14848 here). Logged as `| fastdec=1` in the `[nc] Loaded`
line. `--decode-fast 0` keeps the build-012 code path byte-for-byte (all new branches default `fast_dev = false`).

**(a) Device-side MoE dispatch for decode / verify (T ≤ 6).** New kernel `k_moe_build_tasks_dev`
(`nc_kernels.cu`, declared in `nc_kernels.cuh`): one thread per task = (token t, top-k slot k), task index `i = t·K + k`.
It reads the router's `d_topk_ids[i]` (already on the device), looks up the expert's slot in a per-layer **device copy of
`expert_to_slot`** (`MoeLayerWeights::d_expert_to_slot`, uploaded once in `load()` — static because every expert is
pinned), and writes the four weight pointers (`pool + slot·eb.total() + {0, w1_packed, w1_packed+w1_scale,
w1_packed+w1_scale+w2_packed}`) into `GpuCtx::d_fast_{w1,s1,w2,s2}` plus `tok_idx[i] = i / K` into `d_fast_tok`.
Weights come straight from `d_topk_wts` (already `[T][K]` row-major). In `queue_moe_router(..., fast_dev=true)` the
router D2H copy and `ev_router` record are skipped and the build kernel is enqueued on the same stream;
`sync_and_dispatch_moe(..., fast_dev=true)` returns immediately (no `cudaEventSynchronize`, no host plan, no H2D packet);
`finish_moe_routed` sees `plan.fast_dev`:
- **T = 1 (decode, MTP draft and catch-up steps, kquant any T):** one batched expert kernel over all T·K tasks
  (`nc_mxfp4_experts_gpu_batched` / `nc_kquant_experts_gpu_batched`) reading the device-built pointer lists — exactly
  the task list the host used to build (same order, same pointers, same kernel) → **bit-identical**;
- **verify (T = 2..6, MXFP4):** a second kernel `k_moe_build_groups_dev` builds on the device the same grouped packet
  the host grouping built in `sync_and_dispatch_moe` (per expert e = 0..E−1: its tasks in task order `i = t·K + k`,
  chunks of ≤ 8 tokens; group slot = the chunk leader's task index; unused slots get count 0 with slot 0's pointers so
  the grouped kernels — which decode weights before checking count — read valid memory; one block of 64 threads, shared
  expert-id array, O(n²) with n ≤ 64). `finish_moe_routed` then launches `nc_mxfp4_experts_gpu_grouped` over T·K group
  slots (the same grouped kernels the slow path uses) → the same per-group arithmetic as `--decode-fast 0`; only the
  order of groups in the grid differs, i.e. the atomicAdd order across groups, which is GPU-scheduling dependent in the
  host-grouped path too.

Then the same latent RMSNorm + `up_proj`. No CPU cold experts, no peer, no LRU promotion can occur for a pinned layer, so
none of that code is needed in the fast path; `profile_hits` (eprof) are not updated in fast mode (the eprof file only
orders hot experts for partial-residency placements).

**(b) Async GPU boundary hand-off.** `Impl::dec_b` — one `DecBoundary` per GPU boundary (`n_gpus-1 = 5`): a pinned
bridge of `SINGLE_D2H_MAX_T · R · H · 4 B` (6 × 3 × 3072 × 4 = 221,184 B each, 1.1 MiB total), and an event pair
(`ev_d2h` created on the producer's device, `ev_h2d` on the consumer's device — a CUDA event belongs to the device of
the stream that records it). For `gi > 0` with `fast_dev` the boundary is: producer stream: (if `has_h2d`)
`cudaStreamWaitEvent(ev_h2d)` → `cudaMemcpyAsync(bridge ← d_streams, D2H)` → `cudaEventRecord(ev_d2h)`; consumer stream:
`cudaStreamWaitEvent(ev_d2h)` → `cudaMemcpyAsync(d_streams ← bridge, H2D)` → `cudaEventRecord(ev_h2d)`. No host wait, no
blocking copy. Ordering: the bridge is refilled only after the consumer's previous H2D has completed (device-side wait on
`ev_h2d`); the next step's emb H2D / host emb write are safe because every step ends with a sync on the last GPU's stream
(greedy :5173, logits :5161, verify :5646/:5670, draft :5607), and the last GPU's stream is ordered after each boundary's
D2H by the event chain (`gl` waits `ev_d2h[n-2]`, recorded after stage n-2's blocks, which waited `ev_d2h[n-3]`, ...).

**(c) Whole-block CUDA graphs in fast mode.** With `--cuda-graph 1` and a GDP block (32 of 40 blocks), `run_segment` now
captures the **entire MoE block** — `pre_dispatch()` (wide read, router + device task build, mixer, wide write, shared
FFN) **plus** `block_tail()` (batched experts, latent norm + up_proj, wide write) — as one graph; key gains a bit 26 for
the fast variant. The DSA blocks (8; position-dependent kernel arguments, not capturable) and non-MoE blocks run eager,
still with zero host waits inside the step. A segment capture that fails still falls back to eager exactly as before.

**Stats kept in fast mode:** `total_expert_lookups` and `vram_expert_hits` are incremented by `T·K` per MoE block on the
host (all lookups are VRAM hits); `profile_hits`/`expert_hits` are not (see above).

## 3. Files touched by 0006

| file | change |
| --- | --- |
| `engine/src/nemochonk/nc_kernels.cuh` | declare `nc_moe_build_tasks_dev` (T = 1) and `nc_moe_build_groups_dev` (verify) |
| `engine/src/nemochonk/nc_kernels.cu` | `k_moe_build_tasks_dev` + `nc_moe_build_tasks_dev`; `k_moe_build_groups_dev` + `nc_moe_build_groups_dev` |
| `engine/src/nemochonk/nc_engine.hpp` | `NcEngineOpts::decode_fast` |
| `engine/src/nemochonk/nc_engine.cu` | `MoeLayerWeights::d_expert_to_slot`; `GpuCtx::FAST_TASKS_MAX` + `d_fast_{w1,s1,w2,s2,tok,groups,gtok,gwt}`; `Impl::DecBoundary`/`dec_b`/`decode_fast`; `MoeDispatchPlan::fast_dev`; `queue_moe_router` / `sync_and_dispatch_moe` / `finish_moe_routed` `fast_dev` paths; `run_mtp_batch` fast path; `forward_input_impl` `dfast` (async boundary + whole-block graph + stats); `load()` resolve + allocations; `unload()` frees; `[nc] Loaded … | fastdec=` |
| `engine/src/nemochonk/nc_main.cpp` | `--decode-fast 0|1` help + parse |

## 4. What is NOT fast

- Prefill (T > 6) and the pipelined prefill: unchanged (0005/0005b/0005c).
- `--peer-device`, `--elastic`, partial expert residency, or more than 64 tasks (T·K > 64): `--decode-fast` stays off
  (auto) and prints `[nc] --decode-fast off: …` when forced with `1`.
- Host-RAM conversation parking (`--conversation-cache-mib`), prefix checkpoints, MTP rollback: unchanged (they are
  host-side / once per request).
- `--dump-taps`: `!do_dump` keeps the eager path for the block graph (taps still work; fast device dispatch still applies).

## 5. Known numerical effect

- T = 1 decode (MTP off, and the MTP draft / catch-up steps): **bit-identical** to `--decode-fast 0` (same batched kernel,
  same task order, same pointers; the boundary copies are byte copies of the same `d_streams`).
- Verify (T = 2..6, MXFP4): the device-built grouped packet runs the **same grouped kernels** as `--decode-fast 0`; the
  groups hold the same tokens in the same order. Only the order of groups in the grid may differ (device: leader-task
  order; host: expert-ascending) — both sum into `d_latent_accum` by `atomicAdd`, whose order across blocks is GPU
  scheduling dependent anyway. Device groups hold ≤ 8 tokens (the host uses 4 when expert_latent_dim > 1024; this
  model L = 768 → 8) — with a wider latent the group split, and so float rounding, could differ from the host grouping.
  Correctness gate result: §9.
- (`--decode-fast 0` code path: every new branch defaults to `fast_dev = false` — byte-for-byte the build-012 logic.)

## 6. Expected and measured effect

Expected: removes ~30–31 `ev_router` host waits + 5 boundary stream syncs + 5 blocking 36–108 KB D2H copies per decode
step, the 28 async router D2H copies per verify pass and the per-block host packet build/H2D, and the ~4–5 host launches
per MoE block after each wait (a GDP block becomes 1 graph launch, a DSA block stays eager). Remaining per-step host
waits: the draft loop's 1 sync per draft token (the draft token must reach the host for the CPU embedding dequant), the
head/verify sync (1 for greedy; up to Vlen rows of 1 MiB + CPU sampling × Vlen for temp 1.0).

Measured: §9.

## 7. Patch order

`0001` → `0002` → `0004` → `0005` → `0005b` → `0005c` → **`0006`** (`patch -p1 --fuzz=0` each, on tag v0.2.41).
`0006` is a diff against the 0005b+0005c tree (build-012c) — build-013 applies the whole list.

## 8. Build

`/models-nvme/strata-router/production/builds/strata-build-013-nemochonk-v0.2.41+park+split+p2pfix+pipe+pipefix+pipeplan+fastdec-sm60-sm70-cuda129-20261224-171324`
(same cmake/ninja recipe as 0005-DESIGN §8: CUDA 12.9.86, GCC 12.2, `CMAKE_CUDA_ARCHITECTURES="60-real;70-real"`,
`-DSTRATA_EXPERIMENTAL_SM60=ON`, `-j8`; `nc_unit_test` built too; `strata-nemochonk` sha256 `59db7ef2…`, 6 cubins,
BUILD_INFO.md in the dir). Ancestors in the same ladders: build-012b `…-012b-nemochonk-…+pipefix-sm60-sm70-cuda129-20261224-163309`
(0005b) and build-012c `…-012c-nemochonk-…+pipefix+pipeplan-sm60-sm70-cuda129-20261224-165420` (0005b+0005c).

## 9. Tests and results

All on the 6 cards (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,3,4,2,5, `--gpu-ids 0,1,2,3,4,5`,
A9 flags `--cuda-graph 1 --split-blocks 5,11,17,23,32 --prefill-pipe 0`, `--gen 200` greedy = `--temp 0`):
- GATE 1 (MTP off, greedy 200 tokens): `--decode-fast 0` vs `1`.
- GATE 2 (MTP depth 2, `--mtp-sample 1 --mtp-adaptive 1`, greedy 200 tokens): `--decode-fast 0` vs `1`.
- GATE 3 (Paris): `--chat "What is the capital of France? Answer in one word." --reasoning none --temp 0 --gen 16`, both modes.
- Determinism: repeated runs of the same mode (gate 1 / gate 2 / build-012) to separate the engine's own
  atomicAdd run-to-run nondeterminism from any `--decode-fast` difference.
- CLI decode TGS: `--gen 128` prompt ("The water cycle..."), 2 repeats, MTP off / depth 2 / depth 3 × greedy / temp 1.0,
  build-012b vs build-013.
- nsys decode profiles (build-012b and build-013): `nsys profile -t cuda,nvtx,osrt`, `--gen 128`, 4 configs
  (mtp0 greedy, mtp0 temp 1.0, mtp2 temp 1.0, mtp2 greedy); per-step kernel / sync / memcpy / gap breakdown.

### 9.1 Correctness (build-013 v2b, MEASURED)

- GATE 3 Paris: `--decode-fast 0` → "Paris"; `--decode-fast 1` → "Paris" (both rc 0).
- GATE 1 (MTP off, greedy 200 tokens): fast=0 and fast=1 outputs both match up to the last sentence (line 28) and then
  differ (918 vs 919 B). Same-mode repeats: fast=0 ×3 → 918 / 932 / 933 B (three different texts); fast=1 ×3 → 918 /
  918 / 925 B; fast=0 run 1 **is byte-identical to** fast=1 run 1; build-012b output 925 B (also differs from both
  builds' fast=0 runs at line 28). The engine's greedy decode is run-to-run nondeterministic at near-ties (the MXFP4 w2
  kernels sum the K routed experts with `atomicAdd`: `k_mxfp4_w2_accum_batched` / `..._grouped`), so the differences
  are the engine's own and not `--decode-fast`'s: at T = 1 the fast path runs the same batched kernel with the same task
  list and pointers.
- GATE 2 (MTP depth 2, greedy 200 tokens): fast=0 919 B vs fast=1 935 B, same near-tie point (line 28); MTP acceptance
  varies run-to-run in both modes (fast=0 gate runs 99/183, 99/183, 91/187; fast=1 96/183). v2b runs the device-built
  grouped verify packet through the same grouped kernels as fast=0.
- MTP acceptance at temp 1.0 (the operator's setting): see §9.3 — equal within run-to-run spread.
- Version note: build-013 v1 used the batched kernel for verify and was superseded (different verify dot order vs the
  grouped path); v2 had a token-slot overlap in the device grouping (first token diverged — caught by gate 2); v2b fixes
  the slot layout (`tok_offset = slot * 8`).

### 9.2 nsys decode (build-013 v2b, MEASURED; 6 cards, A9 flags)

MTP off greedy (`b13_mtp0_greedy`, 127 steps, 16.87 ms/step): 0 `cudaEventSynchronize`, 0 blocking `cudaMemcpy`,
1 `cudaStreamSynchronize` (3 µs) + 1 pageable argmax `cudaMemcpyAsync` per step (the end-of-token host wait).
Per step host enqueue: 233 `cudaLaunchKernel` (3.9 µs each), 32 `cudaGraphLaunch` (11 µs each), 10 `cudaStreamWaitEvent`,
10 `cudaEventRecord`; memcpy 5×36 KB D2H + 5×36 KB H2D (bridge copies, ~4 and ~7 µs) + 6 KB emb H2D + 4 B argmax D2H.
Per-step GPU spans (graphs from `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` + eager kernels, one step traced):
d0 2.40 ms, d1 2.87, d2 2.53, d3 2.95, d4 2.43, d5 2.89 — sum 16.1 ms of the 16.87; boundary hand-offs 30–45 µs each;
token hand-off (argmax D2H → host → next emb H2D) ~80 µs. GDP blocks = 32 graphs of 0.12–0.62 ms each; the 8 DSA blocks
stay eager (0.28–0.52 ms of kernels each); the lm_head GEMV on d5 costs 988 µs/token (single biggest kernel).
Bottleneck card: GPU3 (P100-16, nvidia-smi idx 4, blocks 17..22: 4 GDP + 2 DSA) 2.95 ms/token; then GPU5 (2.89, incl.
head) and GPU1 (2.87) — balanced to ±3 %.
MTP depth 2 (`b13_mtp2_greedy` 61 steps, 30.3 ms/step, 1.84 tok/step; `b13_mtp2_t10` 24 steps, 29.6 ms/step): one step
= 2 draft steps (MTP layer + lm_head 0.99–1.03 ms + D2H/sync on d5) + verify T = 3 pass across the 6 stages (d0 4.16,
d1 5.86, d2 5.04, d3 5.80, d4 3.50 ms, d5 ~3.5 ms ≈ 27.8 ms) + verify head (Vlen rows, ~1.0 ms) + sampling; temp 1.0
adds the 1 MiB spec-verify logit rows (D2H 2.0 MiB/step).

### 9.3 CLI decode TGS, build-012b vs build-013 v2b (MEASURED, 6 cards, `--gen 128`, 2 repeats)

| mode | sampling | b12 tok/s | b13 tok/s | tok/s delta | b12 ms/step | b13 ms/step | ms/step delta | b12 / b13 accept (tok/step) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MTP off | greedy | 63.58 | 64.87 | +2.0 % | 15.61 | 15.30 | -2.0 % | - |
| MTP off | temp 1.0 | 62.97 | 65.63 | +4.2 % | 15.54 | 14.91 | -4.0 % | - |
| MTP depth 2 | greedy | 66.14 | 64.89 | -1.9 % | 27.46 | 27.29 | -0.6 % | 48.7 % (1.83) / 46.3 % (1.79) |
| MTP depth 2 | temp 1.0 | 62.67 | 66.83 | +6.6 % | 29.08 | 29.69 | +2.1 % | 49.5 % (1.84) / 55.8 % (2.01) |
| MTP depth 3 | greedy | 65.96 | 65.27 | -1.0 % | 27.91 | 28.59 | +2.4 % | 47.2 % (1.85) / 48.0 % (1.88) |
| MTP depth 3 | temp 1.0 | 61.14 | 61.95 | +1.3 % | 30.36 | 31.05 | +2.3 % | 46.8 % (1.87) / 49.5 % (1.94) |

ms/step = tg time / (tokens / tok-per-step) — removes acceptance differences. **MTP off (pure T=1 decode): the fast path
is -2.0 % (greedy) to -4.0 % (temp 1.0) per step. MTP on: flat** (-0.6 % to +2.4 %, run-to-run spread ±2-3 %): in b12 the
per-MoE-block `ev_router` wait was already hidden behind the block's GPU work at T = 3, so removing it saves nothing
measurable there; the temperature-1.0 acceptance differences are token-stream randomness (short runs hit EOS).

### 9.4 nsys decode: build-012b vs build-013 v2b (MEASURED; per step)

| config | b12 ms/step | b13 ms/step | b12 host blocking | b13 host blocking | b12 kernels+graphs | b13 |
| --- | ---: | ---: | --- | --- | --- | --- |
| MTP off greedy | 17.32 | 16.87 | 28 cudaEventSynchronize (10.63 ms) + 6 cudaStreamSynchronize (2.39 ms) + 5 blocking cudaMemcpy | 0 + 1 (3 µs) + 0 | 324 + 32 | 233 + 32 |
| MTP off temp 1.0 | 17.64 | 17.28 | 28 (10.83 ms) + 8 (4.10 ms) + 5 blocking | 0 + 3 + 0 | 325 + 32 | 234 + 32 |
| MTP depth 2 greedy | 30.37 | 30.30 | 30.2 (18.22 ms) + 7.8 (4.43 ms) + 5.1 blocking | 0 + 2.8 + 0 | 430 + 32 | 348 + 32 |
| MTP depth 2 temp 1.0 | 29.33 | 29.58 | 29.7 (16.54 ms) + 7.9 (4.06 ms) + 5.2 blocking | 0 + 2.9 + 0 | 428 + 32 | 348 + 32 |

GPU work per step (eager kernels + graph spans): b12 16.29 ms vs b13 16.30 ms (MTP off greedy) — the flag removes the
host round-trip *exposure* (−0.45 ms/step at MTP off), not GPU work; MTP depth 2: b12 28.98 vs b13 29.51 ms of GPU work
and step times 30.37 vs 30.30 (the ev_router waits were hidden). Per-device b13 MTP off greedy: 2.40 / 2.88 / 2.53 / 2.95
/ 2.43 / 3.11 ms (d0..d5).
