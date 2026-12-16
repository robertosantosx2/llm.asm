# Strata integration: Qwen3 executor and paged-KV design

**Status:** source-audited design; no runtime integration or performance claim.  
**Upstream scheduler:** llm.asm PR #14, commit `3522596a2c73af16fede0ddc2e085dd97a8d3b07`.  
**SGF adapter:** sgf-rs PR #117, merged as `7e97f8b5c87ffe893400c33ec5c013e5d197bda6`.

## Executive finding

The paged scheduler and the current Qwen3 executor are not connected. A correct integration is not an observer-hook patch: it requires a KV ownership/layout change in the transformer attention path, plus an executor that schedules work against request slots.

The current implementation must remain the reference path until the paged path demonstrates token/logit parity and memory-safety invariants.

## Source-audited current path

- `01-qwen3-inference/main.asm::run_tokens` performs prefill as a serial loop of `transformer_forward(token_id, absolute_pos, compute_logits)`, then performs decode one token at a time.
- `shared/transformer.asm::model_init` allocates two contiguous FP32 KV arrays sized as `n_layers * max_seq * kv_dim * 4` bytes each.
- `shared/transformer.asm::transformer_forward` writes K and V for the current position in every layer before that layer's attention operation.
- With `FAST_Q8=1`, K/V are laid out head-major as `cache[layer, kv_head, position, head_dim]`; the attention kernel assumes contiguous positions and a fixed `max_seq` stride. The legacy path also assumes contiguous storage, with a different layout.
- `g_ctx` and `g_chat_pos` describe one active inference history; there is no request-slot parameter in the current forward ABI.

## Scheduler contract

The scheduler in `00-engine/runtime/scheduler` owns slots, token histories, physical pages, reference counts and slot versions. `sb_plan` emits rows with slot, phase, absolute position, count and version. `sb_complete` validates the row and appends token IDs plus an opaque per-token KV record of the configured fixed stride.

The scheduler's generic record contract does not by itself define an efficient layout for the transformer's layer/head attention traversal. In particular, simply setting the record stride to `2 * n_layers * kv_dim * sizeof(float)` creates a token-major record whose per-layer vectors are widely strided when attention walks positions. Copying the existing contiguous cache into those records after inference would not make paged KV the source of truth and would duplicate memory.

## Required design decisions

### 1. Make KV layout explicit in the scheduler ABI

Before changing inference, define a versioned KV storage contract that describes at least:

- layer count and KV-head/head-dimension geometry;
- element type and bytes per element;
- K/V ordering;
- page-local position order and alignment;
- how a layer/head obtains a contiguous or bounded page span;
- whether a completion supplies a whole token record, a layer slice, or a page/tile payload.

Do not silently reinterpret the existing `kv_bytes_per_token` ABI. Preserve the current opaque-record ABI for existing callers and introduce a versioned or additive API for structured layouts.

### 2. Choose a page layout that matches attention

The layout must let attention traverse the same KV head over a sequence without stepping through unrelated layers. Candidate designs to benchmark:

- **Layer-major page payload:** `[layer][K|V][kv_head][token_in_page][head_dim]`. This matches the transformer layer loop and makes the tokens within one page contiguous for a fixed layer/head. It requires a scheduler API that can address layer/head page spans and a completion path that fills a token across layer slices.
- **Per-layer arenas:** one KV arena per layer, coordinated by a single request/plan owner. This preserves a simple per-layer payload but duplicates slot/version metadata or requires a shared slot/transaction coordinator. Do not ship 28 independent schedulers without proving atomic cross-layer completion and cancellation.
- **Token-major records:** retain only if measurements show the strided attention traversal is acceptable; do not assume it is.

The preferred experiment is layer-major page payload with explicit page-span access. The API and memory ownership must be specified before implementation.

### 3. Introduce a request-aware transformer boundary

The current `transformer_forward(token_id, pos, compute_logits)` has no slot or KV backend. Define an internal request context carrying:

- scheduler arena/owner handle;
- slot ID and expected slot version;
- absolute position;
- staging storage for the current token's per-layer K/V;
- model/KV-layout identity.

The current contiguous backend should continue to satisfy this boundary, so the existing inference path remains a differential oracle. The paged backend must reject stale slot versions and invalid positions before reading or writing KV.

### 4. Preserve causal write/read order

For each token and transformer layer:

1. Compute Q/K/V and apply Q/K normalization and RoPE exactly as today.
2. Stage the current layer's K/V in the current-token staging area.
3. Make that current position visible to this layer's attention together with the prior committed positions.
4. Run attention over the request's paged history.
5. Continue to the next layer.
6. Only after the entire forward pass succeeds, commit the token ID and complete per-layer KV payload to the scheduler.

A failed forward must not publish a partially populated token record. If staging or completion fails, the request must remain at its prior committed length and be safely retryable or cancellable.

### 5. Separate planning from model execution

A scheduler row is a reservation, not proof of completion. The executor must:

- copy the work row before any scheduler mutation;
- validate slot version and position before execution;
- run the row's token sequence in causal order (prefill chunks cannot be evaluated as independent tokens);
- commit only after all tokens in the row have valid outputs/KV;
- emit SGF `WorkPlanned` / `WorkCompleted` events only after the corresponding scheduler operations succeed.

The initial executor can execute rows serially while proving correctness. Parallel execution and continuous batching are later optimization steps.


### Concrete page layout proposal for Qwen3

The first implementation should not use one opaque all-layers-per-token record. Add a separate, additive structured-KV mode while preserving the existing opaque-record ABI unchanged.

For Qwen3-0.6B, the source geometry is 28 layers, 8 KV heads, 128 FP32 elements per head, and 16 tokens per scheduler page. The proposed physical layout is two page pools (K and V), each indexed as:

`[physical_page][layer][kv_head][token_in_page][head_dim]`

Within one page/layer/KV-head, the 16 token vectors are contiguous. This matches the current FAST_Q8 head-major traversal locally, with the difference that logical sequence positions resolve through the slot's page table rather than a single max-sequence stride.

For this geometry:
- bytes per K or V page = `28 * 8 * 16 * 128 * 4 = 1,835,008` bytes;
- combined K+V per page = `3,670,016` bytes (3.5 MiB);
- 128 pages (2,048 token positions) = `469,762,048` bytes (448 MiB) combined, matching the current contiguous K+V cache payload before metadata/alignment.

Proposed additive API shape (names are design placeholders, not an implemented ABI):

```text
sb_create_paged_kv(blocks, slots, max_tokens,
                   n_layers, n_kv_heads, head_dim, element_bytes,
                   cache_nodes) -> arena*
sb_kv_page(arena, slot, layer, kv_head, is_v, logical_page)
    -> borrowed read-only pointer to 16 head_dim vectors
sb_complete_paged(arena, work, token_ids, k_stage, v_stage) -> status
```

The staging input is token-major for the work row, with each token containing all layers and KV heads in a documented canonical order. Completion scatters the staged K/V vectors into their page-local layer/head planes, updates token IDs, and publishes the new logical length only after all copies succeed. A failed completion must leave the row retryable and the slot's committed length unchanged. Page COW copies both K and V planes as one atomic page ownership operation.

The attention path should process the logical sequence page by page. It can write scores into the existing per-head score buffer using each page's K span, apply one softmax over the full valid logical range (not one softmax per page), then accumulate V spans using those global probabilities. A future optimized kernel may use online-softmax merging, but it must be differential-tested against the two-pass reference first. Never concatenate pages into a hidden contiguous shadow cache in the production paged path.

This proposal makes the current memory footprint explicit and keeps the existing Qwen3 per-head vector access contiguous inside each page. It still requires a native page-span implementation, COW tests, and measured attention-kernel performance before adoption.

## Proposed implementation sequence

1. **ABI/layout proposal:** add a versioned scheduler KV-layout contract and page-span API with native unit tests. No changes to Qwen3 inference.
2. **KV backend abstraction:** route existing contiguous cache accesses through a backend interface without changing numerical behavior. Keep the contiguous backend as default.
3. **Paged storage backend:** implement page-local layer/head addressing and staging/commit semantics; test page boundaries, partial pages, COW, clone, truncate, release, cancellation, stale versions and allocation failure.
4. **Single-slot Qwen3 path:** integrate the paged backend for one request slot, with exact token and logits comparison against the contiguous backend for prefill and decode.
5. **Multi-slot executor:** connect `sb_admit` / `sb_plan` / `sb_complete`, prove fairness and cancellation, and map work events into the SGF observer adapter.
6. **Native/QEMU validation:** run the scheduler native rig and Qwen3 smoke path, then test on target hardware only after correctness passes.
7. **Performance gate:** compare prefill/decode throughput, TTFT, memory footprint and page-fault/copy costs against the contiguous baseline. Do not claim improvement from architectural intent alone.

## Required correctness matrix

- Exact prompt tokenization and generated-token parity for deterministic greedy runs.
- Logit parity at every tested position, with documented tolerances if the floating-point reduction order changes.
- Prefill across page boundaries and partial final pages.
- Decode at page boundaries and maximum context length.
- Prefix match/clone and copy-on-write tail mutation.
- Slot reuse with stale planned rows and stale completion rejection.
- Cancellation and failed allocation without partial commit.
- Multiple slots with interleaved prefill/decode and no cross-request KV contamination.
- Chat continuation and `/clear` lifecycle.
- Both `FAST_Q8=1` and the legacy reference path, or an explicit documented scope decision.

## Non-goals for this design slice

- No FFI or unsafe Rust is introduced here.
- No scheduler hook is claimed to be live.
- No KV pointer is exposed to SGF observers.
- No change to model numerics, sampling, tokenizer, or CLI behavior.
- No MSI, QEMU, model, or performance validation is claimed by this document.

## Source references

- `00-engine/runtime/scheduler/README.md`
- `00-engine/runtime/scheduler/scheduler_abi.inc`
- `00-engine/runtime/scheduler/batch.inc`
- `01-qwen3-inference/main.asm`, especially `run_tokens`
- `shared/transformer.asm`, especially `model_init`, `transformer_forward`, KV writes and GQA attention
- [sgf-rs adapter PR #117](https://github.com/robertosantosx2/sgf-rs/pull/117)
- [sgf-rs checkpoint PR #118](https://github.com/robertosantosx2/sgf-rs/pull/118)
