; Serial single-token coordinator for Orchestra scheduler + mem-layer.
%ifndef ORCHESTRA_COMMIT_ABI_INC
%define ORCHESTRA_COMMIT_ABI_INC 1
%include "scheduler_abi.inc"
%include "kv_tx_abi.inc"
%define ORCH_INVALID -16
%define ORCH_PARTIAL_COMMIT -17
%define ORCH_ABORT_FAILED -18
%ifdef ORCHESTRA_COMMIT_IMPLEMENTATION
%define ORCH_DECL global
%else
%define ORCH_DECL extern
%endif
; orchestra_joint_publish(scheduler, work*, kv_pool, kv_slot) -> 0 / error.
; The initial vertical slice requires scheduler slot == KV slot and count == 1.
; orchestra_joint_abort(scheduler, work*, kv_pool, kv_slot) aborts both sides.
ORCH_DECL orchestra_joint_publish, orchestra_joint_abort
%undef ORCH_DECL
%endif
