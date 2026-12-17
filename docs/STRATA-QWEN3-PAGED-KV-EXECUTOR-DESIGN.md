# Strata integration: Qwen3 executor and paged-KV design

**Status:** experimental single-slot paged runtime path under CI validation; no performance claim.  
**Upstream scheduler:** llm.asm PR #14, commit `3522596a2c73af16fede0ddc2e085dd97a8d3b07`.  
**SGF adapter:** sgf-rs PR #117, merged as `7e97f8b5c87ffe893400c33ec5c013e5d197bda6`.
**Scheduler progress:** llm.asm PRs [#18](https://github.com/robertosantosx2/llm.asm/pull/18), [#19](https://github.com/robertosantosx2/llm.asm/pull/19), [#20](https://github.com/robertosantosx2/llm.asm/pull/20), [#22](https://github.com/robertosantosx2/llm.asm/pull/22), [#23](https://github.com/robertosantosx2/llm.asm/pull/23) and [#24](https://github.com/robertosantosx2/llm.asm/pull/24) are merged; [#25](https://github.com/robertosantosx2/llm.asm/pull/25) introduces the request-aware transformer KV backend boundary; [#26](https://github.com/robertosantosx2/llm.asm/pull/26) adds transaction lifecycle callbacks; [#27](https://github.com/robertosantosx2/llm.asm/pull/27) implements the scheduler-backed paged ops and page-wise attention; PR #28 adds opt-in single-slot Linux inference selection and lifecycle handling.

## Implementation checkpoint (2026-12-17)

The scheduler-side structured storage foundation is implemented on `main`, and the transformer boundary is now being refactored:

- PRs #18-#20 add checked page-major geometry, the normative physical-page-major layout and bounded read-only page-span resolution.
- PR #22 adds paired K/V physical pools with refcounts, 64-bit lifetime generations and full-page paired COW.
- PR #23 adds logical slot maps, exclusive page reservation, prefix clone, truncate/release and a committed-length visibility fence.
- PR #24 adds begin/stage-layer/commit/abort for one token, with per-layer K/V staging and a visibility fence that requires every model layer to complete.
- PR #25 moves K/V writes and attention behind a request-aware ops table; the contiguous implementation remains the default. The context carries an opaque backend owner, slot and expected slot version.
- PR #26 brackets each transformer forward pass with begin/commit/abort callbacks, propagates backend failures, and makes `run_tokens` stop rather than sample after a failed transaction. The contiguous callbacks are no-ops.
- PR #27 adds paged begin/store/attention/commit/abort callbacks. Attention resolves committed history a page at a time, reads the current staged token through the transaction span, and applies one global softmax across the complete causal prefix. Its native regression covers a 17-token prefix split across two fragmented physical pages.
- PR #28 adds `--paged-kv` as an explicit single-slot Linux mode, allocates a scheduler-owned pool for the selected context length, omits the duplicate contiguous K/V arena allocation, and resets/releases the slot with chat lifecycle events. The default remains contiguous.

The merged storage-owner changes have native regression coverage for fragmented physical page IDs, COW isolation, clone/truncate/release and pool reclamation. The PR #24 tests additionally exercise staged-layer visibility, duplicate-stage rejection, incomplete commit, abort and retry. GitHub CI also runs the Qwen3-0.6B QEMU smoke path.

The opt-in single-slot path is now wired through `model_init`, `transformer_forward` and `run_tokens`; PR #28 adds a real-model prefill-logit parity gate and a paged decode smoke in GitHub Actions. Until those checks pass, and the same path is validated locally on MSI, do not claim end-to-end parity or performance. The default inference path remains contiguous.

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

### 1. Scheduler geometry and page-span ABI — implemented foundation

The additive helpers are implemented without reinterpreting the legacy opaque `kv_bytes_per_token` ABI:

- `sb_kv_layout_init` and `sb_kv_layout_offset` define checked geometry and coordinate arithmetic.
- `sb_kv_span` resolves one bounded read-only span using an explicit logical-page map and page-generation array.
- The span resolver is deliberately not an allocator. Physical-page allocation, references, generations and COW are implemented by PR #22; logical slot maps, clone/truncate/release and versioning are implemented by PR #23. The all-layer transaction API is in PR #24 and remains subject to CI before merge.

The legacy opaque-record ABI remains unchanged. These additive structured APIs do not yet alter the transformer or executor.

### 2. Normative page layout — decided

The selected layout is **physical-page-major**:

`[physical_page][layer][kv_head][token_in_page][head_dim]`

K and V use separate pools with identical geometry. A physical page owns all layer/head payload for its 16-token range, preserving one page-level allocation, COW and reclamation unit. Logical pages resolve independently to fragmented physical IDs; adjacency must never be assumed. The page-span contract is synchronous, borrowed and read-only.

The former layer-major alternative is deferred. The decision and its rationale are normative in [QWEN3-PAGED-KV-LAYOUT-CONTRACT.md](QWEN3-PAGED-KV-LAYOUT-CONTRACT.md).

### 3. Introduce a request-aware transformer boundary

The `transformer_forward(token_id, pos, compute_logits)` path now dispatches K/V store and attention through a backend ops table. The context carries:

- scheduler arena/owner handle;
- slot ID and expected slot version;
- absolute position;
- staging storage for the current token's per-layer K/V;
- model/KV-layout identity.

The contiguous backend currently satisfies this boundary and remains the default differential oracle. A future paged backend must reject stale slot versions and invalid positions before reading or writing KV. PR #25 does not implement that paged backend.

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

This proposal makes the current memory footprint explicit and keeps the existing Qwen3 per-head vector access contiguous inside each page. Geometry, paired physical pools, slot ownership and a storage-level all-layer transaction are now implemented or in CI. The transformer backend, paged attention and executor integration remain unimplemented; measured attention performance is still an adoption gate.

## Proposed implementation sequence

1. **Scheduler storage owner — merged:** checked geometry/spans, paired K/V physical pools, page generations/refcounts/COW, logical slot maps, prefix clone, truncate/release and version fencing (PRs #18-#20, #22-#23).
2. **All-layer token transaction — PR #24:** begin at the committed tail, stage K and V for each layer, expose only staged current-layer spans, commit only when every layer succeeds, and abort without advancing committed length.
3. **Transformer KV backend boundary — PR #25:** route K/V writes and attention through a request-aware ops table without changing numerical behavior. Keep contiguous storage as the default and differential oracle; PR #27 adds an opt-in paged ops table but does not select it in live inference.
4. **Forward-pass transaction lifecycle — PR #26:** begin before the layer loop, commit after all layers, abort on backend failure, and propagate errors to `run_tokens`.
5. **Paged attention backend — PR #27:** implement transaction callbacks and page-wise causal attention with global softmax; resolve ordered page spans for each layer/head, read the current staged token through the transaction span, and accumulate V without building a hidden contiguous shadow cache. A native synthetic test validates a 17-token prefix across fragmented physical pages. The live inference path does not select it yet.
6. **Single-slot Qwen3 path:** integrate one slot and prove exact token parity plus per-position logit parity for prefill and decode, including partial and full page boundaries.
7. **Executor and SGF producer:** connect `sb_admit` / `sb_plan` / completion to causal execution; emit observer events only after successful scheduler transitions. Preserve single-owner semantics and reject stale work versions.
8. **Multi-slot correctness:** prove interleaved requests, fairness, cancellation, slot reuse, COW, clone/truncate/release and allocation-failure rollback without cross-request KV contamination.
9. **Native/QEMU validation:** run the scheduler native rig, Qwen3 smoke path and differential suite. MSI validation is required before claiming local native execution; QEMU/model validation follows when the executable path is wired.
10. **Performance gate:** compare prefill/decode throughput, TTFT, memory footprint and page-fault/copy costs against the contiguous baseline. Do not claim improvement from architectural intent alone.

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
