; Standalone structured K/V physical-page pool ABI.
; Linux x86-64 System V. All page IDs are allocator-local u32 values.
%ifndef KV_POOL_ABI_INC
%define KV_POOL_ABI_INC 1
%include "scheduler_abi.inc"

%define PKV_K 0
%define PKV_V 1

struc kv_pool
 .mapping_bytes: resq 1
 .blocks:        resd 1
 .free_count:    resd 1
 .page_bytes:    resq 1
 .refs:          resq 1       ; u32[blocks]
 .generations:   resq 1       ; u64[blocks], zero until first allocation
 .free_stack:    resq 1       ; u32[blocks]
 .k_pool:        resq 1       ; byte[blocks][page_bytes]
 .v_pool:        resq 1       ; byte[blocks][page_bytes]
 .refs_bytes:    resq 1
 .generation_bytes: resq 1
 .stack_bytes:   resq 1
 .data_bytes:    resq 1
 .slot_count:    resd 1
 .max_tokens:    resd 1
 .pitch:         resd 1
 .slot_pad:      resd 1
 .slot_mapping:  resq 1
 .slot_mapping_bytes: resq 1
 .slot_maps:     resq 1       ; u32[slot_count][pitch]
 .slot_lengths:  resq 1       ; u32[slot_count]
 .slot_versions: resq 1       ; u64[slot_count]
 .slot_tx_active: resq 1    ; u32[slot_count]
 .slot_tx_pos:    resq 1    ; u32[slot_count]
 .slot_tx_layers: resq 1    ; u32[slot_count][layers]
 .layout:        resb kv_layout_size
endstruc

; sb_kv_pool_create(layout*, physical_pages) -> pool* / NULL
; sb_kv_pool_destroy(pool*) -> 0
; sb_kv_pool_alloc(pool*, u64 *generation_out) -> physical_page / SB_FULL
; sb_kv_pool_retain(pool*, page, generation) -> 0 / SB_INVALID / SB_FULL
; sb_kv_pool_release(pool*, page, generation) -> 0 / SB_INVALID
; sb_kv_pool_cow(pool*, page, generation, u64 *new_generation) -> new page / error
; sb_kv_pool_page(pool*, page, generation, plane) -> borrowed page base / NULL
; A page borrow is synchronous and ends before any pool mutation.
%ifdef KV_POOL_IMPLEMENTATION
%define PKV_DECL global
%else
%define PKV_DECL extern
%endif
PKV_DECL sb_kv_pool_create, sb_kv_pool_destroy, sb_kv_pool_alloc
PKV_DECL sb_kv_pool_retain, sb_kv_pool_release, sb_kv_pool_cow, sb_kv_pool_page
%undef PKV_DECL
%endif
