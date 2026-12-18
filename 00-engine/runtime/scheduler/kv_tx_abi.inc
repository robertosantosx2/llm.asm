; All-layer token transaction ABI for the structured K/V slot owner.
%ifndef KV_TX_ABI_INC
%define KV_TX_ABI_INC 1
%include "kv_slots_abi.inc"

; sb_kv_slot_begin(pool, slot, position) -> 0 / SB_INVALID / SB_FULL
; sb_kv_slot_stage_layer(pool, slot, position, layer, k_heads, v_heads)
;   copies one complete layer's [kv_head][head_dim] K and V vectors.
; sb_kv_slot_tx_span(pool, slot, layer, head, plane, span_out)
;   exposes only the currently staged layer/token as a bounded read-only span.
; sb_kv_slot_commit(pool, slot, position) -> 0 only when every layer is staged.
; sb_kv_slot_abort(pool, slot, position) -> 0; committed length is unchanged.

%ifdef KV_TX_IMPLEMENTATION
%define PKVT_DECL global
%else
%define PKVT_DECL extern
%endif
PKVT_DECL sb_kv_slot_begin, sb_kv_slot_stage_layer
PKVT_DECL sb_kv_slot_tx_span, sb_kv_slot_prepare_commit, sb_kv_slot_publish_commit
PKVT_DECL sb_kv_slot_commit, sb_kv_slot_abort
%undef PKVT_DECL
%endif
