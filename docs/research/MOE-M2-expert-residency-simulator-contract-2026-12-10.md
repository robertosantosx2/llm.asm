# MoE M2 — deterministic expert-residency simulator contract

**Status:** design proposal; no runtime implementation or performance claim.  
**Base:** `integration/qwen3-batched-prefill-avx-vnni-2026-12-03`.  
**Depends on:** MoE M1 CSR grouping primitive in PR #4.  
**Implementation constraints:** pure NASM, SysV x86-64 ABI, CPU-only, caller-owned memory, no libc, no allocator, no filesystem/network/GPU dependency.

## 1. Purpose and non-goals

M2 is a deterministic state-machine simulator for the policy layer of an expert cache. It answers whether a sequence of expert requests can be admitted under a byte budget while respecting pins and a deterministic eviction policy.

M2 does **not** load, copy, map, decompress, quantize, or execute expert weights. A simulated resident expert means only that metadata accounts for its declared byte size. It does not prove that the corresponding bytes exist in RAM, VRAM, or SSD.

Non-goals: model integration, concurrent execution, asynchronous I/O, SSD fallback, GPU placement, NUMA policy, prefetching, batching, expert weight formats, and performance claims. These remain later phases.

## 2. State model

The caller supplies a catalog of E experts. Expert IDs are dense indices in `[0,E)`. Each catalog entry contains immutable `weight_bytes[e]` and mutable metadata:

- `resident[e]`: 0 absent, 1 resident.
- `pin_count[e]`: u64 active pins; nonzero entries are non-evictable.
- `last_touch[e]`: u64 logical LRU timestamp; meaningful while resident.
- `generation[e]`: u64 incremented on absent-to-resident admission; detects stale external handles in later phases.

Global state:

- `budget_bytes`: maximum simulated resident weight bytes.
- `resident_bytes`: sum of `weight_bytes[e]` for all resident experts.
- `clock`: logical monotonic timestamp advanced by successful resident touches/admissions.
- `resident_count`: number of resident experts.

The simulator is single-threaded. Callers must serialize all operations. No atomics or hidden global state are introduced.

## 3. Operations

### 3.1 Request / ensure-resident

Input: expert ID. Output: status and hit/admission classification.

1. Validate descriptor, expert ID, metadata pointers, and catalog sizes.
2. If already resident: advance clock, update `last_touch`, return HIT.
3. If `weight_bytes[e] > budget_bytes`: return TOO_LARGE without mutation.
4. Compute required free bytes. Select enough victims from resident, unpinned experts using LRU order (smallest `last_touch`, then lowest expert ID).
5. If the eligible victim set cannot free enough bytes: return PINNED_CAPACITY without mutation.
6. Preflight all arithmetic, generation increment, clock increment, and selected victim count.
7. Commit evictions and admission; update resident bytes/count, generation, timestamp.
8. Return ADMITTED and the number of evictions.

**Atomicity contract:** every failure leaves all state arrays and global accounting unchanged. The implementation must plan victims before mutating state; it must not evict partially and then fail.

### 3.2 Pin

- Requires the expert to be resident.
- Rejects `pin_count == UINT64_MAX` with OVERFLOW and no mutation.
- Otherwise increments pin count. Pinning does not change LRU time; a separate successful request/touch does.

### 3.3 Unpin

- Requires the expert to be resident and `pin_count > 0`.
- Rejects absent experts or underflow without mutation.
- Decrements pin count. It does not evict immediately.

### 3.4 Touch

- Requires a resident expert.
- Advances the logical clock and writes `last_touch`.
- Rejects clock overflow without mutation.

### 3.5 Validate invariants

A diagnostic operation recomputes resident bytes/count from metadata and checks:
- resident flag is 0 or 1;
- absent experts have pin_count=0;
- resident experts have valid generation (nonzero after first admission);
- sum of resident weights equals `resident_bytes` without overflow;
- recomputed count equals `resident_count`;
- `resident_bytes <= budget_bytes`;
- resident timestamps do not exceed the global clock.

Validation is read-only and returns the first failing expert/index plus a status code.

## 4. Deterministic LRU and fairness

Victim order is ascending tuple `(last_touch, expert_id)`. This removes dependence on iteration order, host timing, random seeds, or hash-table layout. M2 deliberately uses an O(E) scan because it is a correctness simulator, not the eventual high-scale cache data structure.

A successful hit updates recency. Pin/unpin alone does not. Pinned experts are excluded from victim selection. There is no implicit pinning on admission: callers must explicitly pin before relying on residency across subsequent requests.

## 5. ABI and memory ownership proposal

The final NASM ABI must be frozen only alongside the implementation PR. Proposed descriptor fields:

| Field | Type | Meaning |
|---|---|---|
| version, bytes | u32/u32 | ABI version and descriptor size |
| E | u64 | expert count |
| weight_bytes | ptr<u64> | immutable catalog |
| resident | ptr<u8> | mutable resident flags |
| pin_count | ptr<u64> | mutable pin counters |
| last_touch | ptr<u64> | mutable LRU timestamps |
| generation | ptr<u64> | mutable admission generations |
| budget_bytes | u64 | simulated budget |
| resident_bytes | u64 | mutable accounting |
| resident_count | u64 | mutable accounting |
| clock | u64 | logical timestamp |
| scratch_victims | ptr<u64> | caller-owned E-entry victim plan |
| scratch_capacity | u64 | entries available |
| status | u64 | last status |

All pointers and capacities are validated before mutation. The caller allocates and owns every array. No pointer is retained after a call. Descriptor layout, exact status values, and register preservation are implementation gates, not assumed ABI facts in this proposal.

## 6. Status classes

The implementation should distinguish at least:

- OK / HIT / ADMITTED
- NULL_DESCRIPTOR / BAD_ABI / BAD_DIMENSION / NULL_BUFFER
- EXPERT_ID_OUT_OF_RANGE
- TOO_LARGE
- PINNED_CAPACITY
- NOT_RESIDENT
- PIN_UNDERFLOW
- COUNTER_OVERFLOW
- ACCOUNTING_OVERFLOW
- SCRATCH_CAPACITY
- INVARIANT_FAILURE

Exact numeric assignments are deferred to the implementation commit. All error paths must preserve the state.

## 7. Required deterministic test traces

A standalone Linux x86-64 NASM test (no libc) must cover:

1. Empty initial state; first request admits; repeated request is a hit.
2. Budget exactly equal to one expert; second request evicts the first.
3. LRU ordering with three experts and a hit that refreshes recency.
4. Equal timestamps resolved by lowest expert ID.
5. Pinned LRU candidate skipped in favor of the next eligible victim.
6. All possible victims pinned: request fails and byte-for-byte state snapshot is unchanged.
7. Requested expert larger than budget: fail with no mutation.
8. Multi-victim admission: enough unpinned victims selected and exact accounting maintained.
9. Pin/unpin valid sequence; absent pin, double unpin, and pin overflow fail without mutation.
10. Clock and generation overflow fail closed.
11. Invalid IDs, null pointers, insufficient scratch capacity, and malformed descriptor.
12. Invariant checker detects deliberately corrupted accounting and does not repair it.

Every trace must assert status, resident set, pin counts, generations, timestamps, resident bytes/count, and unchanged snapshots on failure. CI must execute the standalone test on Linux x86-64.

## 8. Phase gates

- **M2-A:** freeze descriptor/status contract and implement deterministic single-request state machine.
- **M2-B:** add transactional victim planning and failure-atomic tests.
- **M2-C:** complete edge-case trace matrix and invariant checker.
- **M2-D:** source review and CI matrix; only then label simulator validated.
- **M3:** only after M2, define a separate loader/residency boundary. Real RAM/SSD/VRAM placement requires explicit byte ownership and I/O design; it must not be inferred from this simulator.

## 9. Compatibility constraints

- M1 CSR output is an input source for later scheduling experiments, not a dependency of the M2 core API.
- Preserve the existing Q8_0 v1/v2 paths, batched prefill, AVX2 fallback, and AVX-VNNI 256-bit dispatch. M2 must not alter matmul, transformer, quantization, or inference dispatch.
- AVX-512 remains optional and is not required.
- No GPU requirement or CUDA code.
- Do not claim cache hit-rate, throughput, memory savings, or speedups without a separately specified and measured workload.

## 10. Acceptance criteria

M2 is accepted only when the NASM implementation and test suite satisfy the state, deterministic ordering, and failure-atomicity contracts above; CI executes the tests; source review confirms no allocation, libc, I/O, GPU, hidden global state, or inference-path changes. MSI validation is reserved for a later hardware-facing integration phase and is not required for this policy simulator.
