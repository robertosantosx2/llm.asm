# Orchestra ↔ mem-layer joint transaction contract

**Status:** implemented serial transaction contract, 2026-12-18. The prepare/publish APIs and coordinator are wired into the opt-in paged transformer path: `run_tokens` admits/finishes turns and the backend plans one token per scheduler row.  
**Depends on:** the API compatibility audit and the existing scheduler + structured paged-KV transaction APIs.  
**Scope:** serial single-token vertical slice only.

## 1. Required invariant

For every successful work row, exactly one token becomes visible in both:
1. Orchestra's committed token history and scheduler cursor; and
2. mem-layer's committed KV prefix.

For every failed or stale row, neither committed cursor advances. A partially staged token is never visible to later attention or later work. There must be no externally observable state in which token history contains the token but committed KV does not, or vice versa.

The scheduler row version and mem-layer slot version are separate counters. The coordinator binds their lifetimes but never aliases or equates their numeric values.

## 2. Ownership and binding

- Orchestra owns request admission, token history, work rows, cancellation and scheduler slot generation/version.
- mem-layer owns physical pages, logical page maps, page lifetime generations, COW/refcounts, transaction staging and committed KV length.
- The executor owns activations, logits and sampling.
- A coordinator owns the short-lived cross-subsystem transaction record.

For the implemented single-slot slice, the binding is direct: scheduler slot 0 maps to mem-layer KV slot 0. Each planned row carries the scheduler version; after `sb_kv_slot_begin`, the executor captures `sb_kv_slot_version` and passes it to the coordinator. The coordinator checks both independent fences and rejects a stale KV generation without aborting a newer transaction that reused the numeric slot. A multi-slot implementation must add an explicit persistent scheduler-slot/KV-slot binding table and generation pair; slot number alone will not be sufficient.

## 3. Work-row admission and stale-work rejection

For each planned row:

1. Call `sb_plan` and immediately copy the complete 24-byte row into executor-owned storage. Never retain a pointer into the scheduler's output buffer as the reservation identity.
2. Before model execution, validate:
   - slot is in range and still active;
   - copied row version equals the current scheduler slot version;
   - copied `pos` equals the scheduler's current committed token-history length;
   - `kind` is valid and `count == 1` for this first slice;
   - the scheduler slot is still bound to the same KV slot lifetime;
   - mem-layer slot is live and its committed KV length equals the row's absolute position;
   - the captured KV slot version/lifetime generation is current.
3. A stale, duplicated, reordered, wrong-generation, wrong-position or unsupported row is rejected before transformer execution. It does not begin a KV transaction and does not mutate either committed history.
4. Revalidate the scheduler reservation and binding immediately before publication. A release, cancellation, slot reuse or intervening scheduler mutation invalidates the row.
5. Never infer identity from `slot` alone. Work rows from an earlier slot lifetime must fail even if the numeric slot has been reused.

The KV slot version changes during transaction lifecycle (including begin/commit/abort in the current implementation). Capture and track the expected transaction version returned by the actual mem-layer state; do not compare it blindly to the scheduler row version or to a stale pre-begin snapshot.

## 4. Page acquisition and release

Orchestra does not allocate or free physical pages directly.

- At request admission, bind the scheduler request to an initialized mem-layer slot. The pool's configured capacity is an admission/resource policy, not a per-request promise that all pages are already resident.
- For each token, `sb_kv_slot_begin(pool, kv_slot, position)` is the only page-reservation entry point. It ensures the logical page exists and is writable/exclusive before any layer stores K/V. Allocation/COW failure aborts the row before publication.
- Layer stores use `sb_kv_slot_stage_layer`; attention reads committed history through page spans and the current staged token through `sb_kv_slot_tx_span`. No raw physical-page address escapes mem-layer.
- On successful token publication, retain pages referenced by the committed KV prefix.
- On context truncation, call the mem-layer truncate operation at the same logical boundary as the scheduler history truncation, under the coordinator's serialization boundary. Page references are reclaimed only according to mem-layer's refcount/COW rules.
- On cancellation or request release, invalidate the scheduler generation and release the bound KV slot. A released slot cannot be reused until outstanding work has been invalidated and the KV release has completed.
- On model shutdown, release slots/pool before tearing down memory mappings or model arenas. Cleanup failure remains visible and retryable; it must not discard the only live owner handle.

Do not import upstream #70's bare-metal allocator or #107's Linux single-context mapping into this path. mem-layer remains the sole physical/virtual KV storage authority for the fork's structured backend.

## 5. Joint commit protocol

The current public APIs expose mutating scheduler completion (`sb_complete`) and mutating KV commit (`sb_kv_slot_commit`) separately. Calling either first and hoping the second succeeds is not a valid protocol. Add narrowly scoped, additive prepare/publish operations or an equivalent coordinator primitive.

### State machine

`IDLE → ROW_COPIED → ROW_VALIDATED → BOTH_PREPARED → KV_STAGED → JOINT_PUBLISH → COMMITTED`

Any error before `JOINT_PUBLISH` transitions to `ABORTED`; both committed cursors remain unchanged.

### Required sequence

1. **Copy and validate:** snapshot the row and both ownership/version fences.
2. **Prepare scheduler completion:** validate that the exact row can be completed and reserve the scheduler mutation. This must not append the token or increment the committed history length. No other owner may release/reuse/mutate this slot while the reservation is held.
3. **Begin and stage KV:** begin at the exact mem-layer committed tail; execute one transformer token; stage every model layer. The staged token is readable only by the active transaction.
4. **Prepare KV publication:** verify all layers are staged, the transaction still owns the slot, the expected page generations remain valid, and the commit can complete without allocation or other fallible work.
5. **Revalidate both fences:** scheduler reservation/generation still valid; KV transaction/lifetime generation still valid; absolute positions still agree.
6. **Joint publish:** under one serialized owner/critical section, publish token history and KV committed length. There must be no callback, allocation, cancellation point, observer call or other fallible operation between the two state writes. The coordinator exposes the transition to subsequent work only after both writes complete. This critical section is the logical linearization point.
7. **Complete:** release the scheduler reservation and report success. Emit SGF `WorkCompleted` only after the joint publication is complete.

The implementation must prove that publication after successful prepare is infallible. If either side can still fail after the first publication write, the API must instead supply a tested rollback mechanism that restores both committed cursors and preserves page ownership. Do not ship a best-effort two-call sequence.

### Abort

On any failure before joint publication:
- abort the active mem-layer token transaction;
- abort/release the prepared scheduler completion reservation;
- discard staged token-history data;
- leave scheduler history length and mem-layer committed KV length at the original position;
- propagate the original failure; do not sample or plan dependent work.

If cleanup itself fails, retain the owner handles and report a retryable cleanup fault. Never silently mark the row committed.

## 6. Token-history/KV representation

The scheduler token history is authoritative for token IDs and positions. mem-layer is authoritative for K/V tensors and committed KV length. Do not copy the full K/V tensor into the scheduler's legacy opaque per-token KV record.

For the initial integration, scheduler completion should append token IDs/history without duplicating structured K/V payload. The structured pool remains the sole K/V owner. Any use of the legacy opaque KV-record ABI must be explicitly versioned and must not silently reinterpret its stride or layout.

## 7. Failure and cancellation table

| Failure point | Required result |
|---|---|
| Row copy/validation fails | Reject before model execution; no state change |
| Scheduler prepare fails | Do not begin KV transaction |
| KV begin/page reservation fails | Abort scheduler reservation; no token published |
| Any layer/store/attention fails | Abort KV and scheduler preparation; no token published |
| KV prepare detects incomplete staging or stale page generation | Abort both; committed lengths unchanged |
| Scheduler generation changes before publish | Reject as stale; abort KV |
| KV lifetime/version changes before publish | Reject as stale; abort scheduler preparation |
| Cancellation before publish | Abort both sides |
| Cancellation after publish | Token remains committed; cancellation applies to subsequent work |
| SGF observer queue/encoding fails after publish | Runtime remains committed; report/drop observer event independently |
| Release/reuse races outstanding row | Old row rejected by generation/version fence |

No failure path may sample the next token after a failed row.

## 8. First implementation boundary

- Serial executor only; one scheduler owner per arena.
- Exactly one token per work row (`count == 1`).
- No multi-token row atomicity claim.
- No multi-slot interleaving in this slice.
- No worker parallelism or continuous batching.
- No SGF producer implementation in this slice; SGF remains downstream of successful transitions.
- Contiguous backend remains default and differential oracle; paged path remains opt-in.
- MSI hardware validation of the integrated single-slot paged path remains pending. CI run 50257564272 passed Qwen3-0.6B paged/contiguous prefill parity (`max_abs=0`, `max_rel=0`), paged decode, paged chat reset, the scheduler-backed paged adapter regression and GRUB/QEMU boot.

## 9. Regression coverage and remaining test gates

1. Prepare failure on each side leaves both committed cursors unchanged.
2. Failure injected after every layer stage aborts the KV transaction and scheduler reservation.
3. Duplicate, stale-version, reused-slot, wrong-generation, wrong-position and out-of-order rows are rejected before execution.
4. Cancellation before publish aborts; cancellation after publish preserves the committed token.
5. A successful one-token row advances token history and KV length by exactly one and only once.
6. No next-token sampling or subsequent planning occurs after failed completion.
7. Allocation/COW failure and cleanup failure preserve a recoverable owner handle.
8. Differential logits/token parity against contiguous KV remains intact for the supported test matrix.


## 10. Implemented API checkpoint — 2026-12-18

The serial one-token prepare/publish pieces are now present:
- Scheduler: `sb_prepare_complete`, `sb_publish_complete`, `sb_abort_complete`, `sb_finish`.
- mem-layer: `sb_kv_slot_prepare_commit`, `sb_kv_slot_publish_commit`; legacy `sb_kv_slot_commit` remains a wrapper.
- Coordinator: `orchestra_joint_publish`, `orchestra_joint_abort`.
- Runtime: `run_tokens` turn admission/finish, transformer token-ID forwarding, paged backend work-row planning and coordinator-backed KV commit/abort.

The coordinator requires scheduler slot ID and KV slot ID to match and receives the KV slot version captured immediately after begin. It rejects a stale KV lifetime without aborting a newer transaction that reused the numeric slot. It assumes one serial owner and no concurrent readers during its call; it is not a multi-thread atomic primitive. The opt-in paged transformer executor consumes these APIs one token at a time; the contiguous path remains the default. CI run 50257564272 passed the scheduler-backed paged adapter and Qwen3-0.6B paged/contiguous prefill parity (`max_abs=0`, `max_rel=0`), decode, chat reset and GRUB/QEMU checks. Multi-turn end-to-end chat continuation and MSI hardware validation remain untested.

## 11. Deferred work

After the single-token serial path:
1. serial multi-slot interleaving with independent request contexts and explicit fairness;
2. multi-token prefill rows with row-level staging/rollback semantics;
3. SGF event producer and golden pointer-free fixtures;
4. worker parallelism only after a separate ownership, locking, cancellation and race-validation design.

## References

- Compatibility audit: `docs/ORCHESTRA-MEM-LAYER-API-COMPATIBILITY-AUDIT-2026-12-18.md`
- Current RFC: `docs/ORCHESTRA-SCHEDULER-MEM-LAYER-EXECUTOR-RFC.md`
- Scheduler work-row API: `00-engine/runtime/scheduler/scheduler_abi.inc`, `batch.inc`
- Structured KV transaction API: `00-engine/runtime/scheduler/kv_tx_abi.inc`
- Paged transformer adapter: `shared/kv_paged_backend.asm`
