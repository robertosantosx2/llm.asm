; Logical slot ownership for the structured physical-page pool.
%ifndef KV_SLOTS_ABI_INC
%define KV_SLOTS_ABI_INC 1
%include "kv_pool_abi.inc"

; sb_kv_pool_slots_init(pool, slots, max_tokens) -> 0 / SB_INVALID / SB_FULL
; sb_kv_slot_reserve_page(pool, slot, logical_page, generation_out)
;   -> exclusive writable physical page ID / negative error
; sb_kv_slot_commit_length(pool, slot, new_length) -> 0 / SB_INVALID
;   Caller must have written every layer/head K and V value before publishing.
; sb_kv_slot_truncate(pool, slot, new_length) -> 0 / SB_INVALID
; sb_kv_slot_release(pool, slot) -> 0 / SB_INVALID
; sb_kv_slot_clone(pool, dst, src, length) -> 0 / SB_INVALID / SB_FULL
; sb_kv_slot_length(pool, slot) -> length / SB_INVALID
; sb_kv_slot_version(pool, slot) -> version / SB_INVALID

%ifdef KV_SLOTS_IMPLEMENTATION
%define PKVS_DECL global
%else
%define PKVS_DECL extern
%endif
PKVS_DECL sb_kv_pool_slots_init, sb_kv_slot_reserve_page
PKVS_DECL sb_kv_slot_commit_length, sb_kv_slot_truncate, sb_kv_slot_release
PKVS_DECL sb_kv_slot_clone, sb_kv_slot_length, sb_kv_slot_version
%undef PKVS_DECL
%endif
