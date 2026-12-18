# Paged KV cache, continuous batching and speculative verification

This Linux x86-64 subsystem owns a fixed pool of KV pages and schedules token work for an inference executor. The library and static native test use NASM, GNU ld and Linux memory syscalls. The executor supplies token IDs, target-model decisions and opaque per-token KV records. A Python standard-library harness compares the native implementation with independent references.

```sh
cd 00-engine/runtime/scheduler
make test
```

## Storage and prefix sharing

Call `sb_create(blocks, slots, max_tokens, kv_bytes_per_token, cache_nodes)` once for a model and KV format. It creates a single anonymous mapping for the physical pool, reference counts, free stack, slot tables and optional radix cache. The slot table maps each group of 16 logical tokens to one physical page. A token's payload can hold K and V across all layers. The caller chooses the record width.

- `sb_extend` preflights the page requirement for a whole append. It takes new pages from the free stack in constant time. A shared, partially filled final page is copied on its next write. A full shared page stays shared when the next page is allocated.
- `sb_clone` replaces a destination with a referenced prefix of another slot. `sb_truncate` drops trailing page references and changes the valid length of the tail. `sb_release` cancels outstanding work and returns all of the slot's references. The last reference returns a page to the stack.
- Every free page can satisfy any logical page request, irrespective of its physical neighbours. Each partial tail can leave up to 15 token positions unused. On allocation failure, slot tokens and KV remain intact. Capacity reclamation may have removed inactive cache entries.
- `sb_publish` inserts compressed token edges, splitting at the first mismatching token and at page boundaries. It returns the number of prefix tokens retained, including a partial prefix if all eligible cache nodes are occupied. `sb_match` pins the longest cached prefix in an empty destination, including a match that ends inside an edge. Each slot holds one reference per logical page, regardless of how many radix edges span it.
- Allocation pressure and `sb_evict` trim unpinned radix leaves, retaining ancestors needed by surviving paths. Candidates are ordered by the physical page's last use, then by edge recency when several edges share that page. Eviction scans the bounded node array. A hit walks sibling edges and compares token IDs directly. Setting the node count to zero disables the cache.

## Structured page-major KV layout primitive

The additive `sb_kv_layout_init` / `sb_kv_layout_offset` helpers define and validate the geometry used by a future structured-KV executor. The order is `[physical_page][layer][kv_head][token_in_page][head_dim]`; K and V are separate pools, and each page contains 16 tokens. The existing opaque per-token `sb_create` / `sb_kv` ABI is unchanged.

The initializer computes checked byte strides for one head vector, one 16-token head span, one layer and one complete page. The offset helper validates every coordinate and checked-multiplies/adds the page, layer, head, token and element contributions. It returns an offset relative to the selected K or V pool base; it does not allocate memory, expose pointers, alter scheduler ownership, or connect transformer attention.

Run the standalone native geometry regression with:

```sh
make test-kv-layout
```

This is a layout-arithmetic primitive only. A paged storage owner, page-span lifetime API, transactional token staging/commit, attention traversal and contiguous-vs-paged logit parity remain subsequent work.

## Scheduling

1. Restore any matching prefix into an empty slot. Call `sb_admit` with the absolute prompt length and the number of decode forwards to schedule.
2. Call `sb_plan` with an output row capacity, total token budget and maximum prefill chunk. It scans occupied slots round-robin. Each emitted row names its slot, phase, absolute position, token count and version. Decode contributes one token per slot. Prefill can occupy the remaining budget up to its chunk limit.
3. Legacy callers may pass selected rows to `sb_complete`. The Orchestra single-token path instead calls `sb_prepare_complete` with the token ID before execution; it reserves token-history storage without advancing the visible length. Run the token through mem-layer's `sb_kv_slot_begin` / `sb_kv_slot_stage_layer`, then call `orchestra_joint_publish` only after every layer succeeds. A failure before publication uses `orchestra_joint_abort` and leaves both committed lengths unchanged. A released, rolled back or reused slot rejects obsolete work.
4. A slot reaching its admitted end becomes inactive and keeps its history for publication or inspection. Release it before using it for an unrelated request. Cancellation can release an active slot between batches.

Each arena has one mutation owner. An executor must finish reading borrowed KV pointers before mutating that arena. Use separate arenas for incompatible model weights, positional conventions or KV representations. The ABI and structure layouts for NASM callers are in [scheduler_abi.inc](scheduler_abi.inc).

## Speculative verification

Both verifiers return the accepted draft length and one **pending** token. That token needs its own target-model KV evaluation before appending. The transaction validates the accepted range against an active slot's decode budget. During target evaluation the owner can stage candidate KV, then commit or roll back before planning the slot again.

**Tree verification.** Supply topologically ordered candidates. Each candidate names its parent, proposed ID, a slot holding its target-evaluated KV path and the target's next greedy ID. Supply the target ID at the committed root as well. `sb_verify_tree` follows matching children, checks that the selected backing slot contains the committed prefix and accepted path, then replaces the destination with that prefix by page references. Off-path nodes contribute no committed tokens. A missing child yields the target's correction, and a fully accepted leaf yields its bonus token. Draft slots remain independently owned and can be released after verification.

**Sampled rejection.** Stage a linear draft in the destination after `base`. Supply one target and draft distribution per candidate plus a final target bonus distribution. Use unsigned integer masses over the same vocabulary, with equal positive row totals for each target/draft pair and totals at most `UINT32_MAX`. The caller must use the actual proposal distribution and independent uniform random words.

For draft token `x`, `sb_verify_sample` accepts with probability `min(1, p[x]/q[x])`. On rejection it samples a correction from normalized `max(p-q, 0)` and truncates KV to the accepted prefix. Full acceptance samples a bonus from the final target row. Bounded integer draws use rejection sampling to remove modulo bias. Exactness is relative to the supplied integer distributions. An invalid visited row or exhausted random stream leaves the destination and verdict unchanged. The caller can retry with more random words.

## CPU verification

The rig run used Linux x86-64, NASM 2.15.05, GNU ld 2.38 and Python 3.10.12. Both the static test executable and shared test library have an RW `PT_GNU_STACK`. The deterministic suite exercises:

| Coverage | Cases |
|---|---|
| Allocation, COW, rollback and release | 1,280 simultaneously resident histories, 24,000 seeded mutations and independent reconstruction of physical reference counts |
| Fragmented reuse | 40 rounds of filling 64 pages, freeing alternate owners and consuming every hole with surviving sequences |
| Radix and eviction | 320 longest-prefix comparisons, 3,000 admissions under tight pool/node limits, full and partial pages, in-page divergence and pinned LRU eviction |
| Continuous batching | 2,048 requests through 32 slots with changing token/row budgets, including 2,301 batches that contained both phases |
| Greedy tree differential | 480 trees with 14 candidate nodes each, all acceptance depths 0–3, target-stream equality and bytewise KV rollback |
| Sampled differential | 2,000 seeded chains against a Python integer sampler, invalid inputs, exhausted randomness and an exhaustive rational probability check over a four-token vocabulary |

The harness also stages speculative work while a second slot is prefilling, checks stale completions, rejects a branch beyond its decode budget and observes automatic retirement at the exact limit.

## Bounded page-major span resolver

`sb_kv_span(layout, request, out)` resolves one read-only span for a logical token position. The request supplies the logical sequence length and position, layer, KV head, K/V plane, logical-to-physical page map, physical page count and per-physical-page lifetime generations. The result is a descriptor containing the logical start, bounded token count, physical page ID, generation, pool-relative byte offset, byte length and selected plane.

A result never crosses a 16-token physical-page boundary and is clipped to the logical sequence length, including a partial final page. The resolver validates coordinates, mapping presence, physical-page bounds, nonzero lifetime generation and checked byte arithmetic. It writes the output descriptor only after all checks pass. The page map and generation array are borrowed read-only inputs; the resolver does not allocate storage, return a pointer, retain a page or extend the borrow lifetime. The caller must enforce the single-owner synchronous borrow rule from the layout contract.

Run the standalone span regression with:

```sh
make test-kv-span
```

This helper resolves descriptors over an externally owned mapping; it is not yet a physical page allocator or a complete KV storage owner. Page allocation/reuse, generation advancement, transactional writes and COW remain separate work.


## Paired structured-KV physical page pool

The additive `kv_pool.asm` module introduces a standalone physical-page owner for the structured page-major format. It allocates separate K and V mappings with identical geometry and maintains one reference count and one 64-bit lifetime generation per physical page.

The current native API is:

- `sb_kv_pool_create(layout, physical_pages)` / `sb_kv_pool_destroy(pool)`;
- `sb_kv_pool_alloc(pool, generation_out)`;
- `sb_kv_pool_retain(pool, page, generation)` / `sb_kv_pool_release(pool, page, generation)`;
- `sb_kv_pool_cow(pool, page, generation, new_generation_out)`, which copies the complete K and V page before returning a distinct page ID;
- `sb_kv_pool_page(pool, page, generation, plane)`, a synchronous borrowed page base for internal native code. The borrow ends before any allocator mutation and must never be retained as a durable identity.

Generation zero is invalid. A page whose generation counter would wrap is retired instead of reusing an old identity. The legacy opaque `sb_create` / `sb_kv` ABI is untouched.

This is the physical-pool foundation, not yet the slot/page-map owner or a transactional token writer. Logical slot maps, clone/truncate integration, per-layer staging, commit/abort and transformer attention wiring remain subsequent work. Run `make test-kv-pool` or the complete `make test` suite for native regression coverage.


## Logical slot ownership for structured KV

The next additive layer, `kv_slots.asm`, binds logical token pages to the paired physical K/V pool:

- `sb_kv_pool_slots_init(pool, slots, max_tokens)` creates bounded per-slot logical-page maps, committed lengths and mutation versions.
- `sb_kv_slot_reserve_page(pool, slot, logical_page, generation_out)` returns an exclusive writable physical page. Missing pages are allocated; shared pages are copied in both K and V before the map is switched and the old reference released.
- `sb_kv_slot_clone` retains a complete source prefix before replacing destination mappings; `sb_kv_slot_truncate` and `sb_kv_slot_release` drop no-longer-owned pages.
- `sb_kv_slot_commit_length` is a visibility fence: the caller must have completed every K/V layer/head write before publishing the new length. It validates that all pages covering the new committed prefix exist, then advances the slot version.

The slot map uses logical page order and does not assume physical adjacency. Page IDs remain allocator-local and must be paired with the current pool generation. This layer still does not implement per-layer staging/abort or an all-layer transaction; that is the next correctness gate before transformer integration. Run `make test-kv-slots` for the native slot/COW regression.


## All-layer token transactions

The `kv_tx.asm` layer adds a per-slot token transaction on top of logical slot ownership:

1. `sb_kv_slot_begin(pool, slot, position)` requires the exact committed tail, reserves an exclusive page (including paired K/V COW), clears the per-layer staging bitmap and opens the transaction.
2. `sb_kv_slot_stage_layer(pool, slot, position, layer, k_heads, v_heads)` copies every KV-head vector for that layer into the page-major K and V planes. A layer can be staged only once.
3. `sb_kv_slot_tx_span(pool, slot, layer, head, plane, out)` resolves the current token only for a layer whose K and V writes have completed. The descriptor remains pointer-free and bounded to the current token.
4. `sb_kv_slot_commit(pool, slot, position)` publishes `position + 1` only after every model layer has staged both planes.
5. `sb_kv_slot_abort(pool, slot, position)` closes the transaction without changing committed length. Bytes written beyond the committed tail remain invisible; the reserved page remains owned for retry/reuse.

Begin, commit and abort advance the slot version. Ordinary clone, truncate, direct length publication and page reservation are rejected while a transaction is active. The legacy `sb_kv_slot_commit_length` remains a low-level visibility fence for pre-staged callers; inference should use the all-layer transaction API.

The opt-in paged runtime now uses Orchestra work rows end to end: `run_tokens` admits/finishes turns, the paged backend plans one token per row, and the coordinator publishes scheduler history with mem-layer KV. Scheduler and KV committed lengths are checked against the chat position at admission. Run `make test-kv-paged` for the scheduler-backed paged adapter regression, `make test-orchestra` for joint-commit rollback/stale-generation coverage, and `make test` for the scheduler suite.

## Orchestra joint commit coordinator

`orchestra_commit.asm` composes the scheduler's prepared token-history reservation with mem-layer's prepared all-layer KV transaction:

- `orchestra_joint_publish(scheduler, work, kv_pool, kv_slot, expected_kv_version)` requires a copied one-token row, matching scheduler/KV slot numbers, identical committed positions and the KV slot version captured immediately after `sb_kv_slot_begin`. It prepares KV publication, publishes the scheduler reservation, then publishes KV. A stale KV version retires only the scheduler reservation and never aborts a newer transaction that reused the numeric KV slot.
- `orchestra_joint_abort(scheduler, work, kv_pool, kv_slot, expected_kv_version)` aborts KV only when the current KV slot version still matches the transaction captured after begin; it still retires the scheduler reservation when the KV lifetime is stale. It attempts both aborts even if one cleanup reports an error. On cleanup failure, the caller must retain both owner handles for recovery.
- `ORCH_PARTIAL_COMMIT` reports an invariant violation if KV publication unexpectedly fails after scheduler publication. With the prepared-state fences and single-owner contract, this path is not expected.

The coordinator is serial and single-owner: no callback, allocation, scheduler turn, concurrent reader or worker may observe either owner during its call. It is not a multi-thread atomic transaction. Slot IDs are directly aligned in this first slice; independent slot mapping and multi-slot interleaving remain deferred.

Run `make test-orchestra` or the full `make test` suite for success, incomplete-layer rollback, explicit abort, retry and stale-row coverage.
