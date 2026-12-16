# Qwen3 paged-KV layout and page-span contract

**Status:** normative design decision for the first paged executor implementation. This document resolves the layout alternatives recorded in PR #15 and the geometry primitive merged by PR #18. It does not claim a live paged backend.

## Decision

Use a **physical-page-major, layer-within-page** layout:

`[physical_page][layer][kv_head][token_in_page][head_dim]`

K and V are separate pools with identical geometry and coordinate mapping. A physical page contains 16 token positions for every layer and KV head. The existing checked helpers `sb_kv_layout_init` and `sb_kv_layout_offset` describe byte geometry and offsets relative to the selected K or V pool base.

This retains the layout implemented by PR #18. The alternative `[layer][physical_page][...]` is not selected for the initial implementation.

## Why physical-page-major

The scheduler already allocates, shares, clones, copies and releases one physical page as a single ownership unit. A physical page therefore needs one allocation and one lifetime covering all layers and KV heads for its 16-token range.

With physical-page-major storage:

- one page allocation contains the complete K (or V) payload for every layer and KV head;
- COW copies one complete physical page, preserving a single page refcount and atomic page ownership;
- attention for a fixed layer/head reads a contiguous token/head-dimension span within each visited page;
- traversing a sequence visits its logical pages in token order and obtains one bounded span per page;
- physical pages need not be adjacent, and no API may infer adjacency from physical page IDs.

The layer-major alternative could improve cross-page locality for a fixed layer/head, but would require either coordinated per-layer allocations or a page descriptor spanning multiple independently owned allocations. That complicates atomic COW, rollback and page reclamation before there is evidence that the extra cross-page locality is needed. It is deferred until measurements justify a different allocator contract.

## Geometry and address rules

Let:

- (P=16) tokens per page;
- (L) be layer count;
- (H) be KV-head count;
- (D) be head dimension;
- (E) be bytes per element.

The byte offset in either pool is:

`page * page_bytes + layer * layer_bytes + head * head_bytes + token * token_bytes + element * E`

where:

- `token_bytes = D * E`
- `head_bytes = P * D * E`
- `layer_bytes = H * P * D * E`
- `page_bytes = L * H * P * D * E`

All multiplications and additions must be checked. Coordinates must satisfy `layer < L`, `head < H`, `token < P` and `element < D`. K and V offsets are relative to distinct pool bases; no K/V interleaving is implied.

A physical page ID is an allocator slot, not a stable identity. A future page descriptor must carry the allocator/arena generation and the page lifetime generation. A raw page ID or pointer must never escape as a durable identity.

## Page-span contract

The first storage API must expose a read-only span lookup for one logical sequence, one layer, one KV head and one K/V plane. It returns an ordered list (or iterator) of bounded spans, each containing at least:

- logical token start and token count;
- physical page ID plus its lifetime generation;
- byte offset within the selected K or V pool;
- byte length and element format/layout version.

A span may cover only the valid token prefix of the final partial page. It must never cross a physical-page boundary. The caller must not assume that consecutive logical pages have consecutive physical IDs or addresses.

The span is borrowed. Its validity is bounded by the arena's single mutation-owner rule: the caller must finish reading before any operation that can mutate, COW, truncate, release or reuse the referenced page. The initial implementation remains single-owner and synchronous; asynchronous/GPU leases are explicitly out of scope until a separate completion/lifetime protocol exists.

The span API is read-only. It does not return writable pointers, transfer ownership, increment a reference count implicitly, or authorize the caller to retain a pointer after the borrow ends.

## Write and causal visibility

The storage layer must support writes to a specific page/layer/head/token range without exposing the full pool pointer. Writes are internal to the owner and must validate the page lifetime generation.

The transformer must preserve its current causal order:

1. Compute and RoPE-transform the current layer's K/V exactly as the contiguous backend does.
2. Stage that layer's K/V for the current token.
3. Make the staged current position visible to this layer's attention together with prior committed positions.
4. Complete all layers and the forward pass.
5. Publish the token and all layer K/V atomically only after the forward succeeds.

A failed forward or failed allocation must not advance committed length or expose a partially written token. The storage API design must leave room for a transaction spanning all layer slices; a per-layer write must not independently publish token completion.

## Compatibility and non-goals

- Keep the existing opaque `sb_create` / `sb_kv` scheduler ABI unchanged.
- Keep the contiguous Qwen3 cache as the default and differential reference backend.
- Do not silently reinterpret `kv_bytes_per_token`.
- Do not expose raw pointers or Vulkan/GPU handles to SGF.
- No FFI, asynchronous execution, GPU integration, multi-threaded mutation, attention rewrite, model behavior change or performance claim is part of this contract.
- No storage allocation or runtime integration is implemented by this document.

## Acceptance criteria for the next implementation PR

1. A page owns all layer/head payload for its 16-token range in both K and V pools.
2. Span enumeration follows logical token order across fragmented physical pages.
3. Every span is bounded by one physical page and the valid committed token range.
4. Partial final pages report only valid tokens.
5. Tests cover fragmented page IDs, page boundaries, multiple layers/heads, both K and V planes, invalid coordinates and checked arithmetic.
6. No API assumes adjacent physical IDs imply adjacent memory.
7. The contiguous backend remains untouched and available as the reference path.

## Relationship to prior work

- PR #15 documents the executor integration gap and listed layer-major page payload as an alternative to evaluate.
- PR #18 implements the selected physical-page-major geometry and checked offset primitives.
- This decision makes the PR #18 layout normative for the first storage/span implementation; it does not claim that attention is connected or that this layout is performance-optimal.
