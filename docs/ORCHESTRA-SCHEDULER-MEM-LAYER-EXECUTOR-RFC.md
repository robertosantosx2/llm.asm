# Orchestra scheduler ↔ mem-layer paged-KV executor integration RFC

**Status:** serial single-slot integration implemented in the opt-in paged path; the contiguous backend remains default. Multi-slot and parallel execution are not implemented.  
**Date:** 2026-12-18  
**Depends on:** merged scheduler and mem-layer transaction work (#34–#39), the serial Orchestra coordinator, and the pointer-free SGF-RS `SchedulerWork` mirror.  
**Validation boundary:** GitHub CI run 50257564272 passed scheduler/mem-layer native suites, the scheduler-backed paged adapter, repository build/check-all, Qwen3 paged/contiguous parity, paged decode/chat reset and GRUB/QEMU boot. MSI hardware validation of the integrated single-slot path is still pending. No multi-slot correctness, throughput, or hardware-readiness claim is made.



## 0.1. Implementation checkpoint — 2026-12-18

The following serial transaction primitives are now implemented in the fork:

- `sb_prepare_complete` / `sb_publish_complete` / `sb_abort_complete`: one-token scheduler history reservation, invisible until publication, with page reservation/COW and stale-row fencing.
- `sb_kv_slot_prepare_commit` / `sb_kv_slot_publish_commit`: all-layer KV validation and frozen publication; the original `sb_kv_slot_commit` remains a compatibility wrapper.
- `orchestra_joint_publish` / `orchestra_joint_abort`: compose both prepared sides under the single-owner serial execution rule. The caller passes the KV slot version captured immediately after begin; a stale version is rejected without touching a newer transaction. The first slice requires scheduler slot ID = KV slot ID and one token per row.

These APIs establish a tested coordinator boundary, not a concurrent multi-thread atomic transaction. No concurrent reader/worker may observe either owner during the coordinator call. `run_tokens` now admits and finishes scheduler turns; the paged backend plans one-token work rows and uses the joint coordinator. Multi-slot interleaving, a multi-turn end-to-end conversation regression, the SGF producer and parallel workers remain future slices. MSI hardware validation of the integrated single-slot paged path remains pending.

## 0.2. Runtime integration checkpoint — 2026-12-18

- `transformer_paged_init` creates the mem-layer pool and a one-slot scheduler arena; reset/free operate on both owners.
- `run_tokens` admits turns only when scheduler history length and committed KV length both match the chat position. Chat turns call `sb_finish` to preserve history; one-shot paged runs reset both owners.
- `transformer_forward` forwards the input token ID to the paged backend. The backend plans one work row, prepares scheduler token history, begins/stages KV and publishes/aborts through `orchestra_joint_publish` / `orchestra_joint_abort`, fenced by the KV slot version captured after begin.
- CI run 50257564272 passed the scheduler/mem-layer native suites, paged backend regression, Qwen3-0.6B paged/contiguous prefill parity (`max_abs=0`, `max_rel=0`), paged decode, paged chat reset and GRUB/QEMU boot.
- The end-to-end path is still serial, one slot, one token per row. A multi-turn chat continuation test, MSI hardware validation, multi-slot batching, SGF producer and parallel workers remain open.
## 1. Purpose

Terminology: **Orchestra** is the runtime/integration architecture. **mem-layer** is its memory subsystem, including the structured paged-KV pool. The name *Strata* is intentionally not used for either component, to avoid collision with the established Strata inference engine.

This RFC records the implemented serial integration: scheduler work rows govern opt-in paged request admission and token execution while mem-layer remains the sole owner of structured paged K/V.

In opt-in `--paged-kv` mode, `run_tokens` admits a turn against scheduler and mem-layer committed lengths, then finishes the turn without discarding history in chat mode. Each paged backend begin plans one scheduler row, prepares the token ID, and begins the mem-layer transaction; all-layer KV publication and scheduler history publication go through the joint coordinator. The legacy opaque per-token KV-record ABI remains separate and is not used to store structured K/V.

The serial implementation now achieves the first three properties below; pointer-free SGF observation remains future work:

1. scheduler admission and planning identify the request, slot, phase, position, token count, and version;
2. the executor validates and executes that reservation in causal order;
3. token history and mem-layer KV visibility advance at one well-defined commit point;
4. SGF receives pointer-free lifecycle events only after successful scheduler transitions.

The first implementation should remain serial. Parallel workers and continuous batching are explicitly later work.

## 2. Current ownership boundaries

| Concern | Current / intended owner |
|---|---|
| Request admission, token history, work rows, slot generations/versions | scheduler |
| Physical K/V pages, logical page maps, refcounts, COW, committed KV length | mem-layer pool and slot |
| Model activations, logits, sampling, token execution | Qwen3 executor |
| Cross-subsystem commit coordination | implemented serial Orchestra coordinator |
| Lifecycle observation | SGF adapter/producer; observer must not own runtime state |

The SGF Rust adapter remains a pointer-free metadata mirror. It must not receive K/V addresses, pool internals, allocator handles, or mutable scheduler pointers.

## 3. Non-negotiable invariants

### 3.1 Work-row validity

- Copy the planned row into executor-owned storage before any scheduler mutation that could invalidate or overwrite the returned row.
- Validate the row's slot, phase, absolute position, token count, and slot version immediately before execution.
- A row is a reservation, not proof that its work completed.
- Reject stale versions, reused slots, out-of-order positions, malformed counts, and duplicate completion.
- Never infer a slot's identity from a reusable numeric slot alone; the generation/version fence is part of identity.

### 3.2 Causal execution

- Execute tokens in a row in increasing absolute-position order.
- A prefill chunk is not a set of independent tokens. Each token's attention sees the prior committed prefix plus the preceding tokens in the same causal execution.
- The existing KV transaction is per token and commits after all model layers succeed. Do not claim row-level atomicity for multi-token chunks until a row transaction or a tested rollback/savepoint contract exists.
- Initial vertical slice: require `token_count == 1`. Add multi-token prefill rows only in a later change with explicit row rollback/commit semantics.

### 3.3 KV visibility

- Only a fully successful all-layer forward may publish the token's KV length.
- Staged K/V for an incomplete token is never visible to another request or a later token.
- Slot version and committed position must match the work row.
- Slot reset, release, clone, truncate, and reuse must preserve generation/version fencing.
- The contiguous backend remains the differential oracle and default mode until the integrated path is independently validated.

### 3.4 Token-history / KV atomicity

A scheduler completion and a mem-layer KV commit must not be treated as two unrelated successful calls. A failure between them can leave token history and KV length disagreeing.

The implemented coordinator-level protocol has these properties for the serial one-token slice:

1. **Prepare:** validate the copied work row and reserve every resource needed for completion; stage token-history changes privately; complete all fallible checks and allocations.
2. **KV stage:** run the token through the existing all-layer KV transaction without publishing a committed length prematurely.
3. **Publish:** under the scheduler's serialization/ownership boundary, perform a no-fail publication of both token-history progress and KV visibility as one logical transition. The implementation must identify the exact linearization point and the memory-ordering/locking rule that makes it indivisible to readers.
4. **Abort:** on any failure before publication, discard staged token history and abort the KV transaction; leave both committed positions unchanged.
5. **Recovery invariant:** if the implementation cannot guarantee a no-fail joint publish, it must provide a tested rollback protocol for either side. “Call `sb_complete`, then hope KV commit succeeds” is not acceptable.

Do not implement this by copying the full K/V cache into the legacy opaque per-token record. That would duplicate storage, make the structured pool cease to be the source of truth, and create a token-major layout poorly matched to layer/head attention traversal.

The current public APIs may not expose enough prepare/publish control. If so, add a narrowly scoped scheduler transaction API rather than bypassing scheduler validation or changing the meaning of the legacy record stride. Keep ABI changes additive and versioned.

## 4. Proposed execution state machine

```text
IDLE
  -> ROW_COPIED
  -> ROW_VALIDATED
  -> COMPLETION_PREPARED
  -> TOKEN_KV_STAGED
  -> JOINT_PUBLISH
  -> COMPLETED
```

Any error before `JOINT_PUBLISH` transitions to `ABORTED`, with token history and committed KV position unchanged. A stale row is rejected before model execution. An error after the linearization point is reported as a completed transition plus a separate observer/diagnostic error; it must not be misreported as an uncommitted token.

### Single-token vertical slice

For the first implementation, each planned row contains exactly one token:

1. call scheduler planning and copy the returned row;
2. validate row version/position against the selected mem-layer KV slot;
3. prepare scheduler completion without publishing token history;
4. begin the existing per-token KV transaction;
5. run one `transformer_forward` in causal order;
6. stage all model layers and validate the transaction;
7. publish token history and KV committed length through the coordinator's joint commit point;
8. emit `WorkCompleted` after the scheduler transition has succeeded.

These steps are implemented by `sb_plan`, `sb_prepare_complete`, `sb_kv_slot_begin` / `sb_kv_slot_stage_layer`, and `orchestra_joint_publish` / `orchestra_joint_abort`. The caller passes the KV slot version captured immediately after begin; a stale generation is rejected without aborting a newer transaction. `sb_finish` deactivates a turn while preserving its committed history. The legacy mutating `sb_complete` remains available to other callers.

## 5. Error handling and lifecycle

| Condition | Required behavior |
|---|---|
| Stale slot version / reused slot | Reject before model execution; no state mutation |
| Position mismatch | Reject row; preserve both committed histories |
| KV allocation or begin failure | Abort prepared scheduler completion; no token published |
| Layer/store/attention failure | Abort KV transaction and scheduler preparation |
| Scheduler prepare failure | Do not start transformer execution |
| Joint publish failure | Must be impossible after successful prepare, or have a tested rollback path |
| Cancellation before publish | Abort both staged sides |
| Cancellation after publish | Treat token as committed; cancellation applies to subsequent work |
| Observer queue full / SGF encode failure | Preserve runtime commit; increment/report observer-drop diagnostics |
| Slot release/reuse | Invalidate outstanding rows through version/generation checks |

Cleanup errors must not erase the only owner of a still-live pool, slot, mapping, or reservation. A failed cleanup remains visible and retryable.

## 6. Multi-slot correctness before parallelism

The serial single-token path is now integrated. The next runtime slice is multi-slot interleaving without parallel execution; this isolates ownership and scheduling correctness from data races.

Required cases:

- two or more slots alternate prefill and decode work;
- one slot's page table, token history, committed length, and version never affect another;
- stale work is rejected after slot release/reuse;
- clone and COW preserve prefix isolation;
- truncate/release reclaim pages only when references permit;
- cancellation and allocation failure leave no partial token publication;
- deterministic fairness policy is specified and tested (including tie-breaking);
- a slot cannot be planned concurrently by two owners unless the scheduler contract explicitly supports it;
- model context/backend owner/slot/version are selected from the copied row, not mutable global chat state.

Only after these tests pass should worker parallelism be considered. Parallel execution additionally requires explicit per-slot ownership, synchronization for shared pool metadata, cancellation races, and a documented lock order.

## 7. SGF observer contract

SGF observation is downstream of committed runtime transitions.

- Emit `WorkPlanned` only after a scheduler planning transition has succeeded and the row has been copied into stable metadata.
- Emit `WorkCompleted` only after the joint completion/KV publication succeeds.
- Include only the stable pointer-free fields defined by the SGF adapter contract (slot, kind/phase, position, token count, slot version, and any explicitly versioned status metadata).
- Never include raw pointers, physical page IDs, allocator addresses, model activation addresses, or borrowed spans.
- Observer delivery must be bounded and non-blocking on the inference path. If events can be dropped, expose a monotonic dropped-event counter and document whether ordering is guaranteed.
- Observer failure must not roll back an already committed token or turn a successful inference transition into a false scheduler failure.
- Keep the NASM producer and Rust decoder contract versioned and test golden byte layouts, invalid values, truncation, and event ordering.

The producer is not considered integrated merely because the Rust mirror type exists.

## 8. Implementation slices and PR boundaries

### Slice A — scheduler transaction contract

**Status: DONE.** Additive scheduler and mem-layer prepare/publish/abort APIs plus the tested joint coordinator are merged.

Acceptance:
- no mutation on prepare failure;
- stale/duplicate completion rejection;
- no-fail linearization point or tested rollback;
- explicit ownership and memory-ordering rules;
- legacy opaque KV-record ABI remains unchanged;
- native tests inject failure at every boundary.

### Slice B — serial single-token executor adapter

**Status: DONE for the opt-in paged backend.** `run_tokens` admits/finishes turns and the paged backend plans one token per scheduler row. The contiguous backend remains the default and is not moved onto the paged work-row adapter.

Acceptance:
- contiguous and paged backends both work through the same executor contract;
- no sample or next-token dispatch after a failed row;
- token history and KV committed position remain equal after success and failure;
- deterministic greedy output/logit parity against the contiguous path;
- existing chat reset and cleanup behavior remains intact.

### Slice C — multi-slot serial interleaving

**Deliverable:** execute multiple request slots serially, with independent model request contexts and no cross-slot contamination.

Acceptance:
- interleaving, stale version, slot reuse, COW, cancellation, failure rollback, fairness, and reclamation tests;
- no parallel workers in this slice;
- repeat differential tests for contiguous and paged backends.

### Slice D — SGF event producer

**Deliverable:** emit pointer-free planned/completed events from successful scheduler transitions.

Acceptance:
- golden ABI fixtures shared with SGF-RS;
- events emitted only after the relevant transition;
- event drops are bounded, observable, and do not affect inference correctness;
- no FFI or pointer exposure is introduced by the observer path.

### Slice E — optional parallel execution

Not authorized by this RFC. Requires a separate design/review for worker ownership, synchronization, lock ordering, fairness under contention, cancellation races, and sanitizer/stress coverage.

## 9. Validation matrix

| Layer | Required evidence |
|---|---|
| Scheduler transaction | Native tests for prepare/publish/abort and fault injection |
| KV transaction | Existing all-layer staging/commit/abort tests plus stale-version tests |
| Executor | One-token row execution, error propagation, no sampling after failure |
| Differential | Per-position logits and deterministic token parity vs contiguous backend |
| Multi-slot | Interleaved requests, slot reuse, COW, cancellation, no cross-request contamination |
| SGF | Golden pointer-free event encoding/decoding and ordering/drop tests |
| Integration | CI build/test matrix, Qwen3 model smoke, chat reset, QEMU/GRUB where applicable |
| Hardware | MSI single-slot differential first; only then multi-slot runtime validation |
| Performance | Separate controlled comparison of TTFT, prefill/decode tok/s, memory and page/copy costs; no claims before measurement |

CI run 50257564272 validates the integrated scheduler-row path: Qwen3-0.6B paged/contiguous prefill parity across the 16-token page boundary (`max_abs=0`, `max_rel=0`), paged decode, paged chat reset, native scheduler/coordinator tests and QEMU/GRUB boot. It does not validate multi-slot behavior, multi-turn end-to-end chat continuation or MSI hardware execution.

## 10. Explicit non-goals

- Scheduler ABI, mem-layer transaction APIs, the serial joint coordinator and the opt-in single-slot paged runtime adapter are implemented. The SGF producer remains unintegrated.
- No change to the legacy opaque `sb_plan`/`sb_complete` record semantics without a separately reviewed ABI revision.
- No multi-token row atomicity until row-level staging/rollback is designed and tested.
- No parallel workers, continuous batching, GPU work, or throughput claim.
- No FFI and no KV pointer exposure to SGF.
- No removal of the contiguous backend or default-mode change.
- No claim that the pending MSI validation has occurred.

## 11. Remaining decisions before multi-slot/SGF expansion

Before expanding beyond the single-slot path, review these remaining questions:

1. Which scheduler-owned object is the authoritative request/slot owner, and how is its lifetime tied to the mem-layer KV slot generation?
2. Can scheduler completion be split into prepare and infallible publish, or is a coordinator-owned joint commit primitive required?
3. What is the single linearization point visible to token-history readers and KV attention readers?
4. Is one-token-per-row an acceptable initial contract, with multi-token prefill deferred?
5. What stable event fields and bounded-drop semantics should be frozen for the SGF producer?

Until those questions are answered, do not expand beyond the existing serial single-slot path into multi-slot scheduling or parallel workers.
