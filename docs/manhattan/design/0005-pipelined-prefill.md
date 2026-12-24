# 0005 — nc pipelined N-GPU prefill (`--prefill-pipe 0|1`)

Ticket PIPE-01 (Odysseus), 2026-12-24. Applies on top of `0001` + `0002` + `0004` with `patch -p1 --fuzz=0`.
Built as **build-012** (`strata-build-012-nemochonk-v0.2.41+park+split+p2pfix+pipe-sm60-sm70-cuda129-20261224-155726`).
**NOT run on a GPU yet** — compile-only. §8 has the test commands for when the cards are free.

## 0. Verdict (short)

- **Cause confirmed in source.** The prefill loop (`forward_input_impl`, `nc_engine.cu`) walks chunks in the outer
  loop and the GPUs in the inner loop, and at every GPU boundary the host blocks (`cudaStreamSynchronize(gprev.stream)`
  + synchronous `cudaMemcpy` D2H, `nc_engine.cu:4917-4918` in the build-011 tree). Separately, **every MoE block on
  every GPU blocks the host on `cudaEventSynchronize(g.ev_router)`** (`nc_engine.cu:2552`) to read the router top-k
  ids/weights/latent from the host buffer before building the grouped expert dispatch (and a second host wait on
  `ev_h2d_groups`, `:2691`, in the grouped prefill path). So with one host thread the 6 GPUs run strictly one after
  another: PP ≈ 1 / Σ(stage times). This matches TUNE-01 (MEASURED: PP flat ~293–295 tok/s at 703, 28,302 and
  263.7 at 113,112 tokens; TTFT 96.6 s at 28,302; 429 s at 113,112; one card at 100 %, five at 0 %).
- **Design chosen: (b), one host worker thread per GPU stage** (not (a) host-async boundaries) — because the per-MoE-block
  host waits (router readback for grouped dispatch) are inside every stage and cannot be removed without rewriting the
  MoE dispatch; giving each GPU its own host thread lets the six stages run concurrently even with those waits.
- **Second necessary change:** `--serve` fed `forward_tokens` one `max_chunk` (4096) chunk per call, so a prompt of
  28k tokens was 7 calls with 1 internal chunk each — chunk overlap was impossible. With `--prefill-pipe 1` the serve
  loop hands the engine the whole remainder per call (still split at the prefix-checkpoint `split_pos`) and the engine
  reports PP progress per internal chunk through a new callback; `--prefill-pipe 0` keeps the old loop byte-for-byte.
- **Expected PP gain (INFERRED, not measured):** ideal ~3.5× at 32k, ~5× at 128k; realistic (P100/V100 stage imbalance
  and boundary/host overhead) ≈ **2.5–4× at 32k (≈ 750–1,150 tok/s, TTFT ≈ 25–38 s)** and **≈ 3–4.5× at 128k
  (≈ 850–1,300 tok/s)**. Decode/TGS and single-chunk prompts (≤ 4,096 tokens) unchanged. Details in §7.

## 1. Host-blocking points in the per-chunk / per-block path (build-011 base tree)

Line numbers are the **v0.2.41 + 0001 + 0002 + 0004** tree (`nc_engine.cu` md5 `1ef13037…`, the build-011 tree);
in the 0005 tree they shift ~+250 (`forward_input_impl` 4838 → 4913, serial boundary 4917 → 5004-5005). All in
`engine/src/nemochonk/nc_engine.cu` unless noted.

Per **chunk** (`forward_input_impl`, serial path, `:4838`):

| line | call | when | blocking? |
| --- | --- | --- | --- |
| 4917 | `cudaStreamSynchronize(gprev.stream)` | every GPU boundary `gi>0`, every chunk | **BLOCKING** — waits for the whole previous stage to finish |
| 4918 | `cudaMemcpy(h_streams_bridge, gprev.d_streams, sbytes, D2H)` | every GPU boundary, every chunk (bridge path; P2P off on CT104) | **BLOCKING** sync D2H (the P2P branch at 4912 also syncs first) |
| 4920 | `cudaMemcpyAsync(g.d_streams, h_streams_bridge, H2D, g.stream)` | same | async |
| 5060 / 5072 / 5074 | `cudaStreamSynchronize(gl.stream)` | last chunk only (logits D2H / argmax / final sync) | BLOCKING once per call |
| 1177-1198 | `stage_token_embeddings` (host CPU loop, 4096×3072 bf16 copies / dequant) + `cudaMemcpyAsync(g0.d_emb_in, h_emb_stage, H2D)` at 4875 | every chunk | host work (serialises the chunk loop; CPU-bound ~ms) |
| 4864-4865 | `prefix_kv.on_trunk_write` (host vectors / checkpoint invalidation) | every chunk | host work |
| 1212-1236 | `dump_f32_device` / `dump_bf16_as_f32_device`: `cudaStreamSynchronize` + **blocking** `cudaMemcpy` D2H + file write | only `--dump-taps`, first chunk | BLOCKING when dumping |

Per **MoE block**, per chunk (`sync_and_dispatch_moe` `:2545`, `finish_moe_routed` `:3010`):

| line | call | when | blocking? |
| --- | --- | --- | --- |
| 2517-2526 | `queue_moe_router`: `cudaMemcpyAsync` D2H of router top-k ids/weights/latent into pinned `h_router_d2h` (or `h_topk_*`) + `cudaEventRecord(g.ev_router)` | every MoE block | async (phase 1) |
| **2552** | `cudaEventSynchronize(g.ev_router)` | **every MoE block, every chunk** — then the host reads `h_tids`/`h_twts`/`h_latf` (2577-2579, 2605, 2708) to build the expert buckets / grouped GEMM sizes | **BLOCKING** — the main per-layer host sync |
| **2691** | `cudaEventSynchronize(g.ev_h2d_groups)` when `h2d_groups_pending` | grouped prefill path (T>6, so `can_grp_pkt` at :2696-… is false and every MoE block sets `h2d_groups_pending=true` at :2868-2872) — i.e. **every MoE block after the first** | **BLOCKING** — wait for the previous block's group-table H2D |
| 2696, 2888, 2893 | `cudaEventSynchronize(peer.ev_h2d_groups / peer.main_read_ev / peer.in_h2d_ev)` | `--peer-device` only (inactive on CT104) | BLOCKING when peer active |
| 2994 | `cudaEventSynchronize(g.cpu_ring_ev[cslot])` | when the 4-slot CPU ring is busy (cold host-RAM experts) | BLOCKING (cold experts only) |
| 3001 / 3147 / 3153 | `cpu_pool->start_groups_async` / `wait_groups_async` / `run_groups` | cold host-RAM experts only (**0.00 GiB** host experts in our config: 14848/14848 VRAM) | host CPU work / BLOCKING wait |
| 3067 | `cudaEventSynchronize(g.ev_cold_compute[buf])` | cold PCIe-staged experts only (host-RAM experts; absent here) | BLOCKING (absent here) |
| 3135 | `cudaEventSynchronize(peer.done_ev)` | `--peer-device` only | BLOCKING when peer active |
| 2478, 3177, 3208 | `cudaEventQuery(m.promo_ev / promo_ring_ev)` | every MoE block (LRU promotion) | non-blocking poll |
| — | `cudaMalloc` in the prefill path | none (all allocations happen in `load()`); `cudaMalloc` appears only in `step_mtp_impl` verify rollback (:5690) | — |

Not in the block path: `run_gdp_mixer` / `run_dsa_mixer` / `nc_linear` only enqueue kernels/cuBLAS on `g.stream`
(per-GPU cublas handle + scratch); `nc_gdp_wy_prefill` (`nc_kernels.cu:2170`) only syncs when the debug env
`NCX_WY_CHECK`/`NCX_WY_PROF` is set (`nc_kernels.cu:2265-2286`) — those envs disable `--prefill-pipe` at load.

Per chunk on the last GPU (`forward_input_impl` tail, `:5014-5077`): `run_mtp_step` / `run_mtp_batch` (MTP KV catch-up)
go through the same `sync_and_dispatch_moe` (`ev_router` + `ev_h2d_groups` waits), plus
`cudaStreamSynchronize(gl.stream)` at 5060/5072/5074 for the last chunk only.

After prefill, once per call: `save_prefix_checkpoint` (`:4512`) syncs every `g.stream` (`:4564`); `reuse_prefix`
restore syncs (`:4707`); `reset_state` (`:4508`).

**Conclusion:** per-layer host syncs exist (MoE grouped dispatch) → design **(b)**.

## 2. Design chosen and why

**One host worker thread per GPU stage** (6 threads + the calling thread). Each stage `gi` owns `impl_->gpus[gi]`, its
CUDA stream, its blocks (weights and mutable per-layer state: expert cache/LRU/promotion, `gdp_states`, `dsa_caches`),
its cublas handle and all per-GPU scratch — everything was already per `GpuCtx`/per block. Each stage thread loops over
chunks `c = 0..n_chunks-1` in order. Chunk flow:

```
stage 0 (GPU 0)            stage i (GPU i)                     stage n-1 (last GPU)
  embed chunk c              wait chunk c produced             wait chunk c produced
  blocks b0..b1              async H2D bridge[i-1] -> d_streams  async H2D ...
  async D2H -> bridge[0]     blocks b0..b1                     blocks b0..b1
  ev_d2h; produced=c         async D2H -> bridge[i]            readout + MTP feed + saved_last_h
                             ev_d2h; produced=c                 last chunk: logits/argmax + sync
```

While GPU `i-1` blocks on its own `ev_router`/`ev_h2d_groups` waits for chunk `c+1`, GPU `i` is already running
chunk `c` (its host thread is at a different point of the loop). Classic pipeline parallelism: layer L chunk c needs
layer L-1 chunk c (the hand-off) and layer L chunk c-1 (sequential per-GPU state), which is kept by same-stream FIFO
ordering on each GPU.

Alternative (a) — making the GPU boundary async and keeping one host thread — was rejected because the MoE grouped
dispatch still needs the router top-k ids on the host mid-chunk (`:2552`), so a single host thread could never enqueue
chunk `c+1`'s work on stage 0 while stage 0's GPU is still on chunk `c`.

## 3. Hand-off protocol, buffers, ordering proof

**Buffers (allocated once in `load()` when the flag resolves to 1; freed in `unload()`):**

- `Impl::pipe_b` — one `PipeBoundary` per GPU boundary (`n_gpus-1 = 5`): pinned `bridge` of
  `max_chunk × R × H × 4 B` = 4096 × 3 × 3072 × 4 = **150,994,944 B = 144.0 MiB each → 720 MiB** for 5 boundaries;
  `ev_d2h` and `ev_h2d` (`cudaEventDisableTiming`); mutex + condition variable; `produced`, `consumed`, `closed`,
  `has_h2d`.
- `GpuCtx::h_emb_pipe[2]` + `ev_emb_pipe[2]` — 2-slot embed staging ring on **GPU 0** (trunk embeddings) and the
  **last GPU** (MTP batch embeddings): 2 × 2 × 4096 × 3072 × 2 B = **96 MiB** pinned.
- Total added pinned host RAM ≈ **816 MiB** at chunk 4096 / 6 GPUs (the old 144 MiB `h_streams_bridge` and 24 MiB
  `h_emb_stage` remain allocated for the serial path). Scales linearly with `max_chunk` and `n_gpus-1`
  (`--chunk 2048` halves it; `--prefill-pipe 0` allocates nothing).
- P2P is **not** used on this path (always the pinned host bridge; on CT104 P2P is rejected by 0004 anyway).

**Producer (stage `i-1`) at the end of chunk `c`, stream `S_{i-1}`:**
1. host wait: `bd.consumed + 1 >= c` (CV) — the consumer must have *enqueued* its H2D for chunk `c-1`;
2. if `has_h2d`: `cudaStreamWaitEvent(S_{i-1}, bd.ev_h2d)` — device-side wait until the consumer's H2D of chunk `c-1`
   has finished reading the bridge;
3. `cudaMemcpyAsync(bd.bridge, g.d_streams, sbytes, D2H, S_{i-1})`; `cudaEventRecord(bd.ev_d2h, S_{i-1})`;
4. `produced = c`; notify.

**Consumer (stage `i`) at the start of chunk `c`, stream `S_i`:**
1. host wait: `bd.produced >= c || bd.closed || failed` (CV); break on `closed` with `produced < c`;
2. `cudaStreamWaitEvent(S_i, bd.ev_d2h)`; `cudaMemcpyAsync(g.d_streams, bd.bridge, H2D, S_i)`;
   `cudaEventRecord(bd.ev_h2d, S_i)`;
3. `has_h2d = true; consumed = c`; notify.

**Ordering proof (per boundary; everything is single-producer/single-consumer per boundary):**
- *D2H → H2D*: `ev_d2h` is recorded after the D2H on `S_{i-1}` and waited on `S_i` before the H2D → the H2D reads
  `bridge` only after the D2H completed; the consumer's blocks are enqueued after its H2D on `S_i` (FIFO) → they read
  a complete `d_streams`.
- *Buffer reuse*: a new D2H into `bridge` is enqueued only after (a) the consumer has enqueued its previous H2D
  (host wait `consumed+1 >= c`) and (b) the GPU has finished that H2D (`cudaStreamWaitEvent` on `ev_h2d` ordered
  before the D2H on `S_{i-1}`). So `bridge` is never written while being read.
- *Event re-record*: the consumer cannot start chunk `c` (and re-record `ev_h2d` / enqueue the next H2D) until the
  producer sets `produced = c`, which it does *after* enqueueing the stream wait on the previous `ev_h2d` record; a
  `cudaStreamWaitEvent` snapshots the most recent record at enqueue time → it always waits on chunk `c-1`'s H2D.
  Likewise the consumer's wait on `ev_d2h` is enqueued before the producer can re-record it for `c+1` (that requires
  `consumed >= c`, set after the wait is enqueued).
- *Same-GPU dependencies*: stage `gi`'s thread enqueues chunk `c+1`'s ops on `S_gi` after chunk `c`'s ops (FIFO):
  `d_streams`, `d_final_h`, `d_saved_last_h` and all per-layer state (GDP conv+ssm, DSA K/V + indexer K) are updated
  in chunk order; a DSA/GDP/MoE block lives on exactly one GPU, so its state has one writer thread and one stream.
- *MTP (last GPU)*: the tail of chunk `c` runs on the last stage's thread in chunk order: `wide_read_rmsnorm` →
  `run_mtp_step` (if `done>0 || base_pos>0`) → `run_mtp_batch` (chunk-1 pairs) → `d_saved_last_h` copy → last-chunk
  logits/sync. `mtp.pos` advances sequentially; the MTP KV writes and DSA writes are ordered on `S_{n-1}`.
- *Host state*: `prefix_kv.on_trunk_write` (stage 0) and `prefix_kv.on_mtp_write` (MTP, last stage) share the tracker
  and `checkpoints` → guarded by `Impl::prefix_kv_mu`. `cur_pos_` and `active_tokens_` are written by the calling
  thread after joining from `processed_tokens` (last stage records `done + chunk` after each chunk). Per-stage `NcStats`
  are merged into `stats_` after the join. `gpu_buckets` / `peer_buckets` / `cpu_buckets` (MoE grouped-dispatch scratch,
  previously on `Impl`) moved to `GpuCtx`; `tok_emb_f32_tmp` (shared vector) became a local in
  `stage_token_embeddings`; `h_emb_stage` is not used on this path (per-GPU 2-slot ring with events);
  `cpu_pool->run_groups` is mutex-guarded (`cpu_pool_mu`) and `overlap_cpu=false` is passed for pipelined stages
  (the async pool path is never entered). `impl_->blocks`, `gdp_states`, `dsa_caches`, `mtp`, `placement_` are
  read-only or single-writer per stage.
- *Final sync*: the last chunk's tail runs `cudaStreamSynchronize(S_{n-1})` (logits/argmax or `!defer_final_sync`).
  The last GPU's last chunk waited (event) for the H2D of the last chunk from GPU `n-2`, which waited for that GPU's
  last-chunk D2H, which is after its last-chunk blocks → when `S_{n-1}` is done, every GPU's stream is done.
  `save_prefix_checkpoint` (serve, after the call) is therefore safe.
- *Self-check*: if no STOP was requested and no error occurred, `processed_tokens == T` is enforced
  (`"pipelined prefill completed X of Y tokens"`).
- *Error/STOP*: `fail()` sets an atomic and notifies every boundary CV under its mutex; every wait predicate checks
  `failed`. A stage that breaks closes its outgoing boundary (`closed=true`), which propagates downstream. STOP from
  `prefill_chunk_cb` stops *producing* new chunks (stage 0) and lets in-flight chunks drain (≤ pipeline depth); the
  call returns `true` with `cur_pos_` advanced by the chunks actually completed.

## 4. Flag and serve change

- **`--prefill-pipe 0|1`** (`nc_engine.hpp` `NcEngineOpts::prefill_pipe`, `nc_main.cpp` parse + help line).
  Default `-1` = auto: `1` when `n_gpus > 1 && peer_device < 0 && !elastic`; resolved and logged in `load()` as
  `[nc] Loaded ... | pipe=<0|1>`. It is force-disabled (with a `[nc] --prefill-pipe off: …` line) for
  `peer_device >= 0`, `elastic`, or `NCX_WY_PROF`/`NCX_WY_CHECK`. `0` restores the exact serial path.
- **`--serve`** (`nc_main.cpp`, non-image prefill loop): with the flag enabled (`eng.prefill_pipe_enabled()`),
  `chunk = delta - off` (still cut at `split_pos`) instead of `step_chunk`, and `eng.prefill_chunk_cb` (new
  `std::function<bool(int,int)>` on `NcEngine`, invoked after each internal chunk with tokens done / requested in this
  call) prints the same `PP <done> <total> <ms> <tok/s>` lines as before (once per `max_chunk` chunk) and returns
  `!is_stopped()` so STOP reaches the engine between chunks. `processed = eng.cur_pos() - pos_before` is used to
  advance `off`; `processed < chunk` means STOP drained early → `stopped_prefill = true` (existing `DONE … stopped`
  path). With the flag off, the loop is the old code unchanged (no callback, PP printed after each call).
  The image-placeholder op loop is left as it was (per-op `step_chunk` calls; each call still pipelines if it has >1
  internal chunk).
- The callback is also invoked once per internal chunk in the serial path, so a call that falls back to serial
  (e.g. a trailing chunk ≤ 6) still prints one PP line per chunk.

## 5. What is NOT pipelined

1. **Single GPU** (`n_gpus == 1`) — serial path.
2. **Decode / verify** (`T <= 6`, `--cuda-graph` segments) — serial path exactly as before.
3. **A call whose last chunk is ≤ 6 tokens** (`T % max_chunk ∈ 1..6`, or `max_chunk <= 6`): the whole call runs the
   serial path (keeps the small-chunk and CUDA-graph code untouched). Only the call with the tiny tail is affected —
   e.g. a 32k prompt whose last 3 tokens fall there.
4. **`--elastic 1`**, **`--peer-device`**, and the `NCX_WY_PROF`/`NCX_WY_CHECK` debug envs — auto off at load.
5. **Host-RAM cold experts** (CPU pool / PCIe cold staging): not overlapped across stages (synchronous, mutex);
   irrelevant here (`Host RAM experts: 0.00 GiB`, 14848/14848 VRAM).
6. **P2P fast path** — the pipelined path always uses the pinned host bridge (P2P is off on CT104).
7. **The pipeline ramp/tail** (first/last `n_gpus-1` chunks) and **chunk-count granularity**: speedup is
   `N/(N + n_gpus - 1)` of the ideal; split at `split_pos` for a prefix checkpoint restarts the ramp.
8. **`--dump-taps`** works on the pipelined path (dumps chunk 0's `embed.bin`, `block_00..05`, `block_39` and the
   last chunk's `final_norm.bin`) but the dump itself syncs the dumping GPU's stream — timing runs must not use it.

## 6. Files touched by 0005

| file | change |
| --- | --- |
| `engine/src/nemochonk/nc_engine.hpp` | `#include <functional>`; `NcEngineOpts::prefill_pipe`; `prefill_chunk_cb`; `prefill_pipe_enabled()`; `forward_input_pipelined` declaration |
| `engine/src/nemochonk/nc_engine.cu` | includes; `GpuCtx` embed ring + buckets; `free_all`; `Impl::PipeBoundary`, `pipe_b`, `prefix_kv_mu`, `cpu_pool_mu`; `tok_emb_f32_tmp` → local; bucket moves; `run_groups` lock; `run_mtp_batch` optional embed buffer/event + tracker lock; `load()` resolve + allocation + `pipe=` log; `unload()` free; `forward_input_impl` branch + serial callback; `forward_input_pipelined` |
| `engine/src/nemochonk/nc_main.cpp` | `--prefill-pipe` help + parse; serve multi-chunk prefill + per-chunk callback |

## 7. Expected PP gain (INFERRED, not measured)

MEASURED baseline (TUNE-01 `raw/TUNE-01/A0/`, build-011, chunk 4096, 6 GPUs `[0,1,2,3,4,5]`, split 5/7/7/7/7/7):
short 703 tok PP 295.1 tok/s; 28,302 tok PP 293.0 tok/s (TTFT 96.6 s); 113,112 tok PP 263.7 tok/s (TTFT 428.9 s).
PP is flat across sizes → per-token cost is the sum of the six stages; a 4096-token chunk costs ≈ 4096/293 ≈ 14.0 s serial.

Model: let stage times be `s_i` (sum 14.0 s); serial = `Σ s_i` per chunk; pipelined steady state = `max_i s_i` per
chunk, plus `n_gpus-1` ramp/tail chunks. Speedup = `(Σ s_i / max s_i) · N/(N+n_gpus-1)`.
- Ideal balanced (`max s_i = 14/6 = 2.33 s`): N=7 (28k) → 6·7/12 = **3.5×** (≈ 1,030 tok/s, TTFT ≈ 27 s);
  N=28 (113k) → 6·28/33 = **5.1×** (≈ 1,340 tok/s, TTFT ≈ 84 s); asymptote 6×.
- Realistic: 4 P100 stages run `FP32-SIMT` prefill (sm_60) and 2 V100 stages run `FP16-TC` (sm_70), and block counts
  are 5/7/7/7/7/7 — the slowest stage is probably a P100 with 7 blocks. If `max s_i` is 3.3–4.5 s (1.4–1.9× the mean):
  28k → **750–1,100 tok/s (TTFT 26–38 s)**; 113k → **850–1,300 tok/s (TTFT 87–133 s)**. If P100 prefill is much
  slower than V100 (e.g. 2.5× the mean), the gain drops to ~2.4×. **Needs measurement**; a later split re-balance
  (`--split-blocks`, 0002) can equalise stage times once we see per-stage times.
- Decode TGS: unchanged (decode path untouched). Short prompts ≤ 4096 tokens = 1 chunk: no overlap (≈ same PP;
  adds ~0.3 ms for thread creation).
- MTP: `run_mtp_batch` (chunk-1 tokens) runs on the last stage inside the pipeline; its `ev_router`/`ev_h2d_groups`
  waits are now on the last stage's own thread (they were part of the serial sum; now they are on the critical last
  stage). If the last stage (V100, 7 blocks + MTP) becomes the bottleneck, moving the MTP head load or re-balancing
  the split is the next lever.

## 8. Test commands for the GPU run (when TUNE-01 frees the cards)

Binary (build-012): `/models-nvme/strata-router/production/builds/strata-build-012-nemochonk-v0.2.41+park+split+p2pfix+pipe-sm60-sm70-cuda129-20261224-155726/bin/strata-nemochonk`

Common args (same as TUNE-01 `A0_config.json`; launch env as in `raw/BLD-01/verify-binaries.log`):
```bash
BIN=/models-nvme/strata-router/production/builds/strata-build-012-nemochonk-v0.2.41+park+split+p2pfix+pipe-sm60-sm70-cuda129-20261224-155726/bin/strata-nemochonk
COMMON='--model /models-nvme/llamacpp-models/nemochonk-nano-95b/chips-ud-q4_k_xl/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00001-of-00002.gguf
 --gpu-ids 0,1,2,3,4,5 --ctx 262144 --kv bf16 --vram-reserve-gb 0.375
 --mtp 1 --mtp-gguf /models-nvme/llamacpp-models/nemochonk-nano-95b/unsloth-sidecars/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
 --mtp-depth 3 --mtp-adaptive 1 --mtp-sample 1
 --mmproj /models-nvme/llamacpp-models/nemochonk-nano-95b/unsloth-sidecars/mmproj-BF16.gguf
 --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024'
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,3,4,2,5
PROMPT=$(python3 -c "print(('Write a short paragraph about the ocean and its tides. ' * 600) + 'Summarize the text above in one sentence.')")
```

**(1) Flag resolves and loads** — check the `[nc] Loaded` line shows `pipe=0` / `pipe=1`:
```bash
$BIN $COMMON --prefill-pipe 0 --temp 0 --gen 1 --prompt "hello" 2>&1 | grep '\[nc\] Loaded'
$BIN $COMMON --prefill-pipe 1 --temp 0 --gen 1 --prompt "hello" 2>&1 | grep '\[nc\] Loaded'
```
(Expect `… | chunk=4096 | pipe=0` and `… | pipe=1`.)

**(2) Correctness — greedy answer + taps, 9k-token prompt** (CLI passes the whole prompt to one `forward_tokens`
call, so both modes see the same chunk sequence 4096+4096+808; pipelined path is active for `pipe=1` since every
chunk > 6):
```bash
for m in 0 1; do
  rm -rf /tmp/pipe_taps_$m; mkdir -p /tmp/pipe_taps_$m
  $BIN $COMMON --prefill-pipe $m --temp 0 --gen 64 --dump-taps /tmp/pipe_taps_$m --prompt "$PROMPT" \
      > /tmp/pipe_ans_$m.txt 2> /tmp/pipe_$m.err
done
grep -h 'Prompt tokens' /tmp/pipe_0.err /tmp/pipe_1.err        # expect ~9000 tokens
diff /tmp/pipe_ans_0.txt /tmp/pipe_ans_1.txt && echo GREEDY_MATCH
for f in embed.bin block_00_streams.bin block_01_streams.bin block_02_streams.bin block_03_streams.bin \
         block_04_streams.bin block_05_streams.bin block_39_streams.bin final_norm.bin last_logits.bin logits_top32.txt; do
  cmp -s /tmp/pipe_taps_0/$f /tmp/pipe_taps_1/$f && echo "MATCH $f" || echo "DIFF $f"
done
```
Expect: `GREEDY_MATCH` and every `MATCH` (the CLI also dumps `last_logits.bin` — full 262,144-float logits — and
`logits_top32.txt`; these must be bit-identical because the same kernels run in the same order per chunk). If any
DIFF appears, run `pipe=1` a second time to separate nondeterminism from a race.

**(3) PP measurement (CLI bench, same binary, same window)**:
```bash
for m in 0 1; do
  $BIN $COMMON --prefill-pipe $m --bench --pp 9000,32768 --tg 128 --repeats 1 2> /tmp/bench_$m.err | tee /tmp/bench_$m.out
done
```
Compare the `pp (tok/s)` column for 9000 and 32768 (`pipe=1` should be 2.5–4× faster); decode `tg (tok/s)` should be
the same as `pipe=0`. `pp=9000` has chunks 4096+4096+808 (pipelined); `pp=32768` has 8 × 4096 (pipelined).

**(4) Production path (serve / HTTP) once activated on test port 18091**: start as in TUNE-01 with the build-012
binary (and `--prefill-pipe 0` for A / `--prefill-pipe 1` for B), then run
`python3 experiments/nemochonk-6card-20261224/bench/bench.py --base-url http://127.0.0.1:18091 --plan 32k:2 --warmup 1`
for each; PP/TTFT come from the `DONE` line / server log (`RE_PROMPT`). PP lines per chunk are unchanged.
Also check STOP during a long prompt (`bench.py` cancel or Ctrl-C path) and the 20-slot parking smoke (`PARK-01`
script) because `save_prefix_checkpoint` / conversation-cache paths are exercised after the pipelined prefill.

**(5) Watch on the GPU box**: `free -m` MemAvailable should drop ~816 MiB while the engine is loaded (pinned
bridges, chunk 4096, 6 GPUs); if memory is tight use `--chunk 2048` (≈ 410 MiB) or `--prefill-pipe 0`.
