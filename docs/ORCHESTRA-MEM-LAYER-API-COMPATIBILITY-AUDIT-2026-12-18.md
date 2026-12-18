# Orchestra ↔ mem-layer API compatibility audit

**Status:** source audit, 2026-12-18. No runtime integration is implemented by this document.  
**Scope:** upstream `alesha-pro/llm.asm` PRs #70/#107; fork scheduler PR #14; fork structured paged-KV backend PR #28 and its transaction prerequisites.  
**Terminology:** Orchestra is the runtime/integration architecture; mem-layer is the structured page-pool and KV-memory subsystem.

## Executive decision

Do not import upstream #70 or #107 as a second allocator, and do not replace mem-layer with either implementation. Reuse the *conceptual* mechanisms where appropriate, but preserve the current structured mem-layer pool as the single owner of paged K/V. The missing integration is a transaction coordinator between scheduler token history and mem-layer KV publication, not another page allocator.

## Compatibility matrix

| Source | Actual responsibility and contract | Reusable | Do not duplicate / incompatibility |
|---|---|---|---|
| Upstream #70 | Bare-metal paged pool, logical block tables per session, shared physical blocks, page recycling, per-session state; 32-token blocks in its documented implementation. | Design lessons for shared-pool ownership, logical-to-physical mapping, release/reuse discipline and session isolation. | Its bare-metal allocator, tables and lifecycle are not a drop-in Linux mem-layer API. It does not provide our scheduler work-row ↔ structured KV transaction coordinator. |
| Upstream #107 | Linux one-context virtual mapping for paged KV. A mapping backs the context; the table points at 32-token strips; `kv_reserve` grows the logical backed prefix and `kv_trim` uses `madvise(MADV_DONTNEED)`. | Linux-specific lessons on lazy virtual backing and reclaiming pages after truncation. | It is not a shared physical-page pool with independent slot maps, page generations, COW/refcounts or per-slot structured transactions. Importing it would create a second KV ownership model. |
| Fork #14 scheduler | `sb_admit`, `sb_plan`, `sb_complete`, `sb_release`; work rows carry `slot`, `kind`, `pos`, `count`, `version`. `sb_complete` checks active state, version, exact current length/position, phase and count before extending token history. Release deactivates and increments the version, invalidating outstanding work. | Admission, round-robin work planning, versioned reservations, token-ID history, stale-row rejection, cancellation/release semantics. | `sb_complete` is currently a mutating append, not a prepare-only operation. It cannot alone coordinate an independent mem-layer KV commit. |
| Fork #28 + transaction layer | Opt-in Linux single-slot paged path. A structured pool and slot are initialized; transformer ops call per-token begin, stage each layer, expose bounded staged spans, commit or abort. Attention reads committed history page-wise and the current staged token. Slot version is checked around backend operations. | This is the K/V storage and transaction authority to retain. Reuse its layout, pool/slot APIs, per-token staging, spans, version fencing and abort/commit semantics. | The current `run_tokens` loop still bypasses `sb_plan`/`sb_complete`; the backend is single-slot. Do not copy structured K/V into scheduler's opaque per-token payload. |

## Source-level findings

### Upstream #70

The PR adds a bare-metal shared paged KV pool with session-private block tables and workspaces. Pages are mapped on demand, returned on clear/context trimming, and zeroed before reuse. Session inference is serialized. This confirms a useful ownership pattern, but it is a different memory backend and execution environment from our Linux structured pool.

### Upstream #107

The Linux implementation explicitly differs from the bare-metal pool: one anonymous mapping represents the context, and the block table indexes strips into that mapping. `kv_reserve` establishes backing for the requested prefix; `kv_trim` reduces the backed prefix and advises the kernel to discard pages. This is virtual-memory reclamation, not cross-slot page allocation or reference-counted physical page ownership.

### Scheduler #14

The public work-row layout is 24 bytes: four u32 fields (`slot`, `kind`, `pos`, `count`) and a u64 `version`. `sb_plan` snapshots the slot version and current absolute position. `sb_complete` rejects inactive slots, changed versions, position mismatch, invalid phase/count, and out-of-budget completion before calling `sb_extend`. `sb_release` deactivates the slot, increments its version and truncates its contents.

Important limitation: the row version belongs to the scheduler arena. It is not the mem-layer slot version and must not be compared as if the two counters were one ABI field.

### Structured mem-layer transaction API

The structured KV ABI exposes:
- `sb_kv_slot_begin(pool, slot, position)`: only at the exact committed tail; reserves/makes the page exclusive and starts one token transaction.
- `sb_kv_slot_stage_layer(...)`: stages one complete layer and rejects duplicate layer writes.
- `sb_kv_slot_tx_span(...)`: exposes the currently staged token/layer through a bounded read-only span.
- `sb_kv_slot_commit(pool, slot, position)`: publishes only after all layers have been staged.
- `sb_kv_slot_abort(pool, slot, position)`: aborts staging without advancing committed length.
- `sb_kv_slot_version`: supplies the independent slot-version fence.

The paged transformer backend checks pool geometry and the captured slot version, stages each layer, resolves historical spans only from committed history, reads the current token from the transaction span, and refreshes the context's expected KV version after begin/commit/abort. This is the correct storage boundary for Orchestra.

## Ownership decision

| State | Sole owner |
|---|---|
| Request admission, token IDs/history, work rows, scheduler slot generation/version | Orchestra scheduler |
| Physical K/V pages, logical page map, page generations/refcounts, committed KV length | mem-layer |
| Activations, logits, sampling and transformer execution | Qwen3 executor |
| Cross-owner prepare/publish/abort protocol | New Orchestra transaction coordinator |
| Pointer-free lifecycle observation | SGF producer, downstream of successful transitions |

The scheduler's opaque legacy KV-record ABI remains separate. For the integrated executor, token IDs/history and structured K/V must not be mirrored by storing the full K/V record in the scheduler arena.

## Integration gaps established by this audit

1. The runtime currently executes the direct single-slot path; it does not consume copied scheduler work rows or complete them through `sb_complete`.
2. Scheduler completion mutates token history. mem-layer commit independently mutates committed KV length. Calling one and then the other leaves a failure window.
3. Scheduler row version and mem-layer slot version are distinct fences with different mutation rules.
4. mem-layer transaction begin itself advances its slot version; the executor must track the transaction's expected version rather than assuming it remains equal to the pre-begin value.
5. The current backend is single-slot. No multi-slot executor, joint commit, or continuous batching is established by PR #28.
6. Existing CI parity is bounded to the documented Qwen3-0.6B test; it does not validate scheduler-row integration or multi-slot behavior. MSI validation of the existing single-slot path remains a separate gate.

## Required next step

Add a narrowly scoped, additive scheduler/coordinator transaction contract:
- prepare scheduler completion without publishing token history;
- validate and prepare mem-layer commit after all layers are staged;
- publish both under one serialized ownership boundary with a single logical visibility point and no fallible operation between the two publications, or provide tested rollback;
- abort both prepared sides on any pre-publication failure;
- bind scheduler slot generation to the corresponding mem-layer slot lifetime, while keeping their numeric versions distinct.

The first executor slice must remain serial and require one token per work row. Multi-token row atomicity, multi-slot interleaving and parallel workers remain later slices.

## References

- Upstream #70: https://github.com/alesha-pro/llm.asm/pull/70
- Upstream #107: https://github.com/alesha-pro/llm.asm/pull/107
- Fork scheduler #14: https://github.com/robertosantosx2/llm.asm/pull/14
- Fork paged backend #28: https://github.com/robertosantosx2/llm.asm/pull/28
- Current scheduler ABI: `00-engine/runtime/scheduler/scheduler_abi.inc`
- Current scheduler planner/completion: `00-engine/runtime/scheduler/batch.inc`
- Structured KV transaction ABI: `00-engine/runtime/scheduler/kv_tx_abi.inc`
- Paged transformer adapter: `shared/kv_paged_backend.asm`
