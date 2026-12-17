# Strata integration: Qwen3 executor and paged-KV design

**Status:** opt-in single-slot paged runtime path integrated; Qwen3-0.6B CI parity and smoke tests pass; MSI hardware/performance validation pending.  
**Upstream scheduler:** llm.asm PR #14, commit `3522596a2c73af16fede0ddc2e085dd97a8d3b07`.  
**SGF adapter:** sgf-rs PR #117, merged as `7e97f8b5c87ffe893400c33ec5c013e5d197bda6`.
**Scheduler progress:** llm.asm PRs [#18](https://github.com/robertosantosx2/llm.asm/pull/18), [#19](https://github.com/robertosantosx2/llm.asm/pull/19), [#20](https://github.com/robertosantosx2/llm.asm/pull/20), [#22](https://github.com/robertosantosx2/llm.asm/pull/22), [#23](https://github.com/robertosantosx2/llm.asm/pull/23) and [#24](https://github.com/robertosantosx2/llm.asm/pull/24) are merged; [#25](https://github.com/robertosantosx2/llm.asm/pull/25) introduces the request-aware transformer KV backend boundary; [#26](https://github.com/robertosantosx2/llm.asm/pull/26) adds transaction lifecycle callbacks; [#27](https://github.com/robertosantosx2/llm.asm/pull/27) implements the scheduler-backed paged ops and page-wise attention; PR [#28](https://github.com/robertosantosx2/llm.asm/pull/28) is merged as `9fca0b8ee9477bb9465e679ec8c1293b03464b3f`, adding opt-in single-slot Linux inference selection and lifecycle handling.

## Implementation checkpoint (2026-12-17)

The scheduler-side structured storage foundation and opt-in single-slot transformer integration are implemented on `main`:

- PRs #18-#20 add checked page-major geometry, the normative physical-page-major layout and bounded read-only page-span resolution.
- PR #22 adds paired K/V physical pools with refcounts, 64-bit lifetime generations and full-page paired COW.
- PR #23 adds logical slot maps, exclusive page reservation, prefix clone, truncate/release and a committed-length visibility fence.
- PR #24 adds begin/stage-layer/commit/abort for one token, with per-layer K/V staging and a visibility fence that requires every model layer to complete.
- PR #25 moves K/V writes and attention behind a request-aware ops table; the contiguous implementation remains the default. The context carries an opaque backend owner, slot and expected slot version.
- PR #26 brackets each transformer forward pass with begin/commit/abort callbacks, propagates backend failures, and makes `run_tokens` stop rather than sample after a failed transaction. The contiguous callbacks are no-ops.
- PR #27 adds paged begin/store/attention/commit/abort callbacks. Attention resolves committed history a page at a time, reads the current staged token through the transaction span, and applies one global softmax across the complete causal prefix. Its native regression covers a 17-token prefix split across two fragmented physical pages.
- PR #28 integrates `--paged-kv` as an explicit single-slot Linux mode, allocates a scheduler-owned pool for the selected context length, omits the duplicate contiguous K/V arena allocation, and resets/releases the slot with chat lifecycle events. The default remains contiguous.

The merged storage-owner changes have native regression coverage for fragmented physical page IDs, COW isolation, clone/truncate/release and pool reclamation. The PR #24 tests additionally exercise staged-layer visibility, duplicate-stage rejection, incomplete commit, abort and retry. GitHub CI also runs the Qwen3-0.6B QEMU smoke path.

Final PR #28 CI passed `make all`, `make check-all`, the legacy transformer assembly build, the scheduler native suite, Qwen3-0.6B paged decode/chat-reset tests, and the QEMU/GRUB smoke. A 20-token real-model prefill crossed the 16-token page boundary and produced exact contiguous/paged logits (`max_abs=0`, `max_rel=0`, identical argmax). MSI-local validation and performance measurement remain pending; no throughput improvement is claimed. The default inference path remains contiguous.

## Executive finding

The Qwen3 executor is now connected to structured paged KV for one request slot through direct begin/stage/attention/commit/abort calls. This is not yet continuous batching: `run_tokens` does not obtain work rows from `sb_plan` or report them through `sb_complete`, and no SGF observer producer is installed. Multi-slot request scheduling remains a separate integration phase.

The contiguous backend remains the default and differential oracle. The exact CI parity result is evidence for the tested Qwen3-0.6B input, not a general performance or all-context correctness claim.

## Source-audited current path

- `01-qwen3-inference/main.asm::run_tokens` performs prefill as a serial loop of `transformer_forward(token_id, absolute_pos, compute_logits)`, then performs decode one token at a time.
- `shared/transformer.asm::model_init` allocates two contiguous FP32 KV arrays sized as `n_layers * max_seq * kv_dim * 4` bytes each in the default mode. With `--paged-kv`, it omits those duplicate arrays and initializes paired scheduler-owned physical page pools.
- `shared/transformer.asm::transformer_forward` dispatches K/V writes and attention through a request-aware ops table. The paged implementation stages each layer into the slot's private page, exposes the current token to causal attention, and commits only after every layer succeeds.
- With `FAST_Q8=1`, K/V are laid out head-major as `cache[layer, kv_head, position, head_dim]`; the attention kernel assumes contiguous positions and a fixed `max_seq` stride. The legacy path also assumes contiguous storage, with a different layout.
- `g_ctx` carries a backend owner, slot and version fence. `run_tokens` and `g_chat_pos` still represent one active history; no multi-request work-row scheduler is wired into the forward loop.

## Scheduler contract

The scheduler in `00-engine/runtime/scheduler` owns slots, token histories, physical pages, reference counts and slot versions. `sb_plan` emits rows with slot, phase, absolute position, count and version. `sb_complete` validates the row and appends token IDs plus an opaque per-token KV record of the configured fixed stride.

The scheduler's generic record contract does not by itself define an efficient layout for the transformer's layer/head attention traversal. In particular, simply setting the record stride to `2 * n_layers * kv_dim * sizeof(float)` creates a token-major record whose per-layer vectors are widely strided when attention walks positions. Copying the existing contiguous cache into those records after inference would not make paged KV the source of truth and would duplicate memory.

## Required design decisions

### 1. Scheduler geometry and page-span ABI — implemented foundation

The additive helpers are implemented without reinterpreting the legacy opaque `kv_bytes_per_token` ABI:

- `sb_kv_layout_init` and `sb_kv_layout_offset` define checked geometry and coordinate arithmetic.
- `sb_kv_span` resolves one bounded read-only span using an explicit logical-page map and page-generation array.
- The span resolver is deliberately not an allocator. Physical-page allocation, references, generations and COW are implemented by PR #22; logical slot maps, clone/truncate/release and versioning are implemented by PR #23. The all-layer transaction API is implemented by PR #24 and covered by native commit/abort regression tests.

The legacy opaque-record ABI remains unchanged. The structured pool/slot/transaction APIs now back the opt-in single-slot transformer path; the legacy opaque `sb_plan`/`sb_complete` batch interface remains separate.

### 2. Normative page layout — decided

The selected layout is **physical-page-major**:

`[physical_page][layer][kv_head][token_in_page][head_dim]`

K and V use separate pools with identical geometry. A physical page owns all layer/head payload for its 16-token range, preserving one page-level allocation, COW and reclamation unit. Logical pages resolve independently to fragmented physical IDs; adjacency must never be assumed. The page-span contract is synchronous, borrowed and read-only.

The former layer-major alternative is deferred. The decision and its rationale are normative in [QWEN3-PAGED-KV-LAYOUT-CONTRACT.md](QWEN3-PAGED-KV-LAYOUT-CONTRACT.md).

### 3. Introduce a request-aware transformer boundary

The `transformer_forward(token_id, pos, compute_logits)` path dispatches K/V store and attention through a backend ops table. The context carries the ops-table pointer, an opaque backend owner, slot ID and expected slot version. The absolute token position is passed to each backend callback; the model's current K/V vectors remain in the existing activation buffers and are staged directly into the slot's reserved page. The pool owns the checked KV layout metadata.

The contiguous backend remains the default differential oracle. The paged backend validates the slot version and geometry before beginning work, fences reads/writes against the expected version, and exposes only bounded read-only spans for attention. It is selected only by `--paged-kv`.

### 4. Preserve causal write/read order

For each token and transformer layer:

1. Compute Q/K/V and apply Q/K normalization and RoPE exactly as today.
2. Stage the current layer's K/V into the slot's reserved private physical page.
3. Expose that staged position to this layer's attention together with prior committed positions through a bounded transaction span.
4. Run attention over the request's paged history.
5. Continue to the next layer.
6. Only after the entire forward pass succeeds, commit the structured KV token by advancing its visible length. Token-ID history remains in the current executor; this structured KV pool does not replace the legacy opaque work-record/token-history ABI.

A failed forward must not advance committed KV length or expose incomplete K/V. If staging or completion fails, the slot must remain at its prior committed length and be safely reset or retried.

### 5. Separate planning from model execution

A scheduler row is a reservation, not proof of completion. The executor must:

- copy the work row before any scheduler mutation;
- validate slot version and position before execution;
- run the row's token sequence in causal order (prefill chunks cannot be evaluated as independent tokens);
- commit only after all tokens in the row have valid outputs/KV;
- emit SGF `WorkPlanned` / `WorkCompleted` events only after the corresponding scheduler operations succeed.

The initial executor can execute rows serially while proving correctness. Parallel execution and continuous batching are later optimization steps.


### Implemented page layout and single-slot path

The runtime uses a separate structured-KV mode while preserving the existing opaque-record ABI unchanged.

For Qwen3-0.6B, the source geometry is 28 layers, 8 KV heads, 128 FP32 elements per head, and 16 tokens per scheduler page. The selected physical layout uses two page pools (K and V), each indexed as:

`[physical_page][layer][kv_head][token_in_page][head_dim]`

Within one page/layer/KV-head, the 16 token vectors are contiguous. This matches the current FAST_Q8 head-major traversal locally, with the difference that logical sequence positions resolve through the slot's page table rather than a single max-sequence stride.

For this geometry:
- bytes per K or V page = `28 * 8 * 16 * 128 * 4 = 1,835,008` bytes;
- combined K+V per page = `3,670,016` bytes (3.5 MiB);
- 128 pages (2,048 token positions) = `469,762,048` bytes (448 MiB) combined, matching the current contiguous K+V cache payload before metadata/alignment.

Implemented NASM API families include checked layout/span resolution (`sb_kv_layout_init`, `sb_kv_layout_offset`, `sb_kv_span`), paired pool/slot ownership (`sb_kv_pool_create`, `sb_kv_pool_slots_init`, `sb_kv_slot_clone`, `sb_kv_slot_truncate`, `sb_kv_slot_release`), and all-layer transactions (`sb_kv_slot_begin`, `sb_kv_slot_stage_layer`, `sb_kv_slot_tx_span`, `sb_kv_slot_commit`, `sb_kv_slot_abort`). The transformer exposes these through `kv_backend_paged_ops` and selects them only when `--paged-kv` is requested.

The current single-slot path calls the structured slot/transaction APIs directly; it does not yet convert scheduler `work` rows into model execution. The older proposed `sb_create_paged_kv` / `sb_complete_paged` work-row interface is not the active ABI: structured pool ownership and KV transactions are separate APIs, while the legacy opaque-record/token-history ABI remains unchanged. Each layer writes its K/V vectors into the reserved page; the transaction exposes the current layer's staged KV to attention and publishes the new KV length only after all layers commit. Page COW copies both K and V planes as one atomic page ownership operation.

Paged attention processes the logical sequence page by page. It writes scores using each page's K span, applies one softmax over the full valid logical range (not one softmax per page), then accumulates V spans using those global probabilities. A future optimized kernel may use online-softmax merging, but it must be differential-tested against the two-pass reference first. The production paged path never concatenates pages into a hidden contiguous shadow cache.

The implemented page layout keeps Qwen3 per-head vector access contiguous inside each page. Geometry, paired physical pools, slot ownership, all-layer transactions, paged attention and the opt-in single-slot transformer path are integrated. At a 2,048-token context, the paired K/V payload is 448 MiB; paged mode avoids allocating a second contiguous copy. Multi-slot executor scheduling, SGF event production, MSI validation and measured performance remain open gates.

## Remaining integration sequence

1. **Scheduler storage owner — merged:** checked geometry/spans, paired K/V physical pools, page generations/refcounts/COW, logical slot maps, prefix clone, truncate/release and version fencing (PRs #18-#20, #22-#23).
2. **All-layer token transaction — PR #24 merged:** begin at the committed tail, stage K and V for each layer, expose only staged current-layer spans, commit only when every layer succeeds, and abort without advancing committed length.
3. **Transformer KV backend boundary — PR #25 merged:** route K/V writes and attention through a request-aware ops table. Keep contiguous storage as the default and differential oracle.
4. **Forward-pass transaction lifecycle — PR #26 merged:** begin before the layer loop, commit after all layers, abort on backend failure, and propagate errors to `run_tokens`.
5. **Paged attention backend — PR #27 merged:** implement transaction callbacks and page-wise causal attention with global softmax; resolve ordered page spans for each layer/head, read the current staged token through the transaction span, and accumulate V without building a hidden contiguous shadow cache. A native synthetic test validates a 17-token prefix across fragmented physical pages.
6. **Single-slot Qwen3 path — PR #28 merged:** integrate one slot, pool lifecycle, `--paged-kv`, chat reset and failure cleanup. CI proves exact 20-token prefill-logit parity across a page boundary, paged decode and chat reset. MSI validation remains pending.
7. **Executor and SGF producer:** connect `sb_admit` / `sb_plan` / completion to causal execution; emit observer events only after successful scheduler transitions. Preserve single-owner semantics and reject stale work versions.
8. **Multi-slot correctness:** prove interleaved requests, fairness, cancellation, slot reuse, COW, clone/truncate/release and allocation-failure rollback without cross-request KV contamination.
9. **Native/QEMU validation — CI passed:** scheduler native rig, Qwen3-0.6B contiguous/paged differential prefill, paged decode/chat reset, both transformer build modes and QEMU/GRUB smoke. Run the same differential and resource checks on MSI before claiming local hardware readiness.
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
- No `sb_plan`/`sb_complete` work-row producer or SGF observer hook is claimed to be live; the opt-in single-slot path calls structured slot/transaction APIs directly.
- No KV pointer is exposed to SGF observers.
- No change to tokenizer or sampling policy; `--paged-kv` is an explicit new CLI option and selects a different attention storage backend.
- CI Qwen3-0.6B model parity and QEMU/GRUB validation are complete; no MSI-local or performance validation is claimed.

## Source references

- `00-engine/runtime/scheduler/README.md`
- `00-engine/runtime/scheduler/scheduler_abi.inc`
- `00-engine/runtime/scheduler/batch.inc`
- `01-qwen3-inference/main.asm`, especially `run_tokens`
- `shared/transformer.asm`, especially `model_init`, `transformer_forward`, KV writes and GQA attention
- [sgf-rs adapter PR #117](https://github.com/robertosantosx2/sgf-rs/pull/117)
- [sgf-rs checkpoint PR #118](https://github.com/robertosantosx2/sgf-rs/pull/118)
