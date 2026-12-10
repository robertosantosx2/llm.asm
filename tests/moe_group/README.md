# MoE M1 CSR grouping primitive

This directory contains an isolated M1 routing-grouping primitive. It is not wired into model inference.

## Build and run

From this directory:

```sh
make test
```

Requires NASM, GNU-compatible `ld`, and Linux x86-64. The repository pull-request CI invokes this target in its build job. The test binary uses the Linux exit syscall directly; there is no libc or C implementation.

## ABI

`moe_group_build(struct moe_group_desc *d)` follows the SysV x86-64 calling convention. The descriptor is 88 bytes:

| Offset | Field | Type |
|---:|---|---|
| 0 | T | u64 token count |
| 8 | K | u64 selected expert slots per token |
| 16 | E | u64 expert count; must be nonzero |
| 24 | route_ids | pointer to T*K u32 expert IDs, token-major |
| 32 | expert_counts | pointer to E u64 counts |
| 40 | expert_offsets | pointer to E+1 u64 exclusive offsets |
| 48 | token_slots | pointer to T*K u64 flattened input-slot IDs |
| 56 | counts_capacity | u64 number of available u64 entries |
| 64 | offsets_capacity | u64 number of available u64 entries |
| 72 | slots_capacity | u64 number of available u64 entries |
| 80 | status | u64 status code |

Output for expert e is the half-open range `token_slots[expert_offsets[e] .. expert_offsets[e+1])`. Each value is the flattened token/selection slot index `token*K + selection_slot`.

## Semantics

- Expert IDs are u32 and must be less than E.
- Duplicate expert IDs within one token are accepted as distinct routing slots. Each input slot appears exactly once in the output.
- Stable scatter preserves original flattened input-slot order within each expert.
- `T=0` is accepted when K and E are nonzero; route and token-slot pointers may be null because no slots are read or written. Counts and offsets buffers remain required.
- K=0 and E=0 are rejected.
- The routine checks T*K overflow, E+1 overflow, capacities, required pointers and all IDs before modifying output buffers.
- It uses caller-owned buffers only; no allocation, expert loading, cache state, concurrency, GPU or model-specific routing policy.

## Status codes

| Code | Meaning |
|---:|---|
| 0 | success |
| 1 | null descriptor |
| 2 | invalid dimensions (K=0 or E=0) |
| 3 | integer overflow |
| 4 | insufficient output capacity |
| 5 | required output/input buffer pointer is null |
| 6 | expert ID outside [0,E) |

## Scope and limitations

M1 proves the CSR grouping contract only. It does not implement expert residency, RAM/SSD/VRAM placement, pin/refcounts, eviction, loader integration, threading, or inference execution. The standalone NASM test covers stable grouping, duplicate IDs within one token, T=0 with null route/slot pointers, capacity rejection without output mutation, T*K and E+1 overflow, invalid K, and invalid expert IDs without output mutation. CI execution validates this test on its Linux x86-64 runner; it is not MSI hardware validation.
