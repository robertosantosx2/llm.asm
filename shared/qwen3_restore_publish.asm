; ============================================================================
; qwen3_restore_publish.asm — validated, turn-boundary Qwen3 restore publish.
;
; int64 qwen3_publish_restore(const qwen3_restore_publish_config *cfg)
;
; cfg (64 bytes):
;   +0  candidate mapping base
;   +8  candidate mapping size
;   +16 candidate K pointer
;   +24 candidate V pointer
;   +32 aligned physical tensor stride
;   +40 validated 224-byte metadata envelope pointer
;   +48 metadata length (must be 224)
;   +56 reserved (zero)
;
; Return:
;   0  published; previous KV mapping released
;   1  published; previous mapping could not be unmapped (leak warning)
;   <0 prepare/validation failure; live KV/session state is unchanged
;
; Caller precondition: invoke synchronously on the sole session-manager thread
; strictly between run_tokens calls, after all worker dispatches have returned.
; The metadata bytes must already have passed the FlashKV v1 decoder/CRC gate.
; This function rechecks semantic fields and runtime identities but does not
; perform storage I/O or recompute the metadata CRC.
; ============================================================================
BITS 64
DEFAULT REL

%include "constants.inc"

EXTERN g_ctx
EXTERN g_chat_pos
EXTERN opt_chat
EXTERN opt_think
EXTERN opt_raw
EXTERN opt_temp
EXTERN opt_topp
EXTERN opt_max_tok
EXTERN opt_rng
EXTERN sys_munmap
EXTERN qwen3_ensure_runtime_identity
EXTERN qwen3_ensure_model_layout_fingerprint

GLOBAL qwen3_publish_restore

%define EINVAL 22
%define ESTALE 116
%define EOVERFLOW 75
%define EBUSY 16
%define META_BYTES 224
%define META_MAGIC 0x314d533351564b46

; Reject overlap between candidate [r13, candidate_end) and a context-owned
; range [g_ctx+base_off, g_ctx+size_off). Empty (0,0) ranges are ignored.
%macro CHECK_NO_OVERLAP 2
    mov     rax, [rbx + %1]
    mov     rcx, [rbx + %2]
    test    rax, rax
    jz      %%empty_base
    test    rcx, rcx
    jz      .publish_bad
    mov     rdx, rax
    add     rdx, rcx
    jc      .publish_overflow
    cmp     r13, rdx
    jae     %%no_overlap
    cmp     rax, [rsp]
    jae     %%no_overlap
    jmp     .publish_stale
%%empty_base:
    test    rcx, rcx
    jnz     .publish_bad
%%no_overlap:
%endmacro

SECTION .text
qwen3_publish_restore:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; locals + 16-byte call alignment

    test    rdi, rdi
    jz      .publish_bad
    mov     rbp, rdi
    lea     rbx, [rel g_ctx]

    ; Runtime identity caches are lazy; populate them before comparing metadata.
    call    qwen3_ensure_runtime_identity
    test    rax, rax
    js      .publish_return
    call    qwen3_ensure_model_layout_fingerprint
    test    rax, rax
    js      .publish_return

    ; Candidate ownership/configuration.
    mov     r13, [rbp + 0]              ; mapping base
    mov     r14, [rbp + 8]              ; mapping size
    mov     r8,  [rbp + 16]             ; K pointer
    mov     r9,  [rbp + 24]             ; V pointer
    mov     r15, [rbp + 32]             ; aligned tensor stride
    mov     r12, [rbp + 40]             ; validated metadata envelope
    cmp     qword [rbp + 48], META_BYTES
    jne     .publish_bad
    cmp     qword [rbp + 56], 0
    jne     .publish_bad
    test    r12, r12
    jz      .publish_bad

    ; Envelope fixed header (CRC and full binary decode were checked upstream).
    mov     rax, META_MAGIC
    cmp     [r12 + 0], rax
    jne     .publish_bad
    cmp     word [r12 + 8], 1
    jne     .publish_bad
    cmp     word [r12 + 10], 0
    jne     .publish_bad
    cmp     word [r12 + 12], META_BYTES
    jne     .publish_bad
    cmp     word [r12 + 14], META_BYTES
    jne     .publish_bad
    cmp     dword [r12 + 16], 0
    jne     .publish_bad

    ; Session ID and generation are independently nonzero identifiers.
    cmp     qword [r12 + 24], 0
    je      .publish_bad
    cmp     qword [r12 + 32], 0
    je      .publish_bad
    cmp     qword [r12 + 40], 0
    je      .publish_bad

    ; Match manifest fingerprint and exact runtime model/tokenizer identities.
    lea     rsi, [r12 + 48]
    lea     rdi, [rbx + CTX_LAYOUT_FINGERPRINT]
    mov     ecx, 32
    cld
    repe    cmpsb
    jne     .publish_stale

    lea     rsi, [r12 + 80]
    lea     rdi, [rbx + CTX_MODEL_DIGEST]
    mov     ecx, 32
    repe    cmpsb
    jne     .publish_stale

    lea     rsi, [r12 + 112]
    lea     rdi, [rbx + CTX_TOKENIZER_DIGEST]
    mov     ecx, 32
    repe    cmpsb
    jne     .publish_stale

    ; Only the audited Qwen3 FAST_Q8=1 / FP32 / little-endian adapter is valid.
    cmp     dword [r12 + 144], 1
    jne     .publish_stale
    cmp     dword [r12 + 148], 1
    jne     .publish_stale
    cmp     dword [r12 + 152], 1
    jne     .publish_stale
    cmp     dword [r12 + 156], 1
    jne     .publish_stale

    ; Exact effective runtime geometry.
    mov     eax, [r12 + 160]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jne     .publish_stale
    mov     eax, [r12 + 164]
    cmp     rax, [rbx + CTX_N_KV_HEADS]
    jne     .publish_stale
    mov     eax, [r12 + 168]
    cmp     rax, [rbx + CTX_HEAD_DIM]
    jne     .publish_stale
    mov     eax, [r12 + 172]
    cmp     rax, [rbx + CTX_MAX_SEQ]
    jne     .publish_stale
    mov     eax, [r12 + 164]
    mov     ecx, [r12 + 168]
    mul     rcx
    test    rdx, rdx
    jnz     .publish_overflow
    cmp     rax, [rbx + CTX_KV_DIM]
    jne     .publish_stale

    ; chat_pos, generation options and resumable-chat flags.
    mov     eax, [r12 + 176]
    test    eax, eax
    jz      .publish_bad
    cmp     eax, [r12 + 172]
    ja      .publish_bad
    mov     [rsp + 24], rax             ; chat_pos

    mov     eax, [r12 + 180]
    test    eax, eax
    jz      .publish_bad
    cmp     eax, MAX_GEN_TOKENS
    ja      .publish_bad
    mov     [rsp + 44], eax             ; opt_max_tok

    mov     eax, [r12 + 184]
    test    eax, 1
    jz      .publish_bad               ; opt_chat required
    test    eax, 0xfffffff8
    jnz     .publish_bad
    mov     [rsp + 32], eax             ; session_flags

    ; Temperature: preserve exact finite binary32 bits. The codec/runtime
    ; contract treats every finite value <= 0 (including negative zero) as
    ; greedy; only strictly positive values select sampling.
    mov     eax, [r12 + 188]
    mov     edx, eax
    shr     edx, 23
    and     edx, 0xff
    cmp     edx, 0xff
    je      .publish_bad               ; reject NaN and infinities
    mov     [rsp + 36], eax             ; retain the original bits unchanged
    mov     edx, [r12 + 196]
    mov     ecx, eax
    and     ecx, 0x7fffffff             ; magnitude, so -0.0 is also zero
    test    ecx, ecx
    jz      .temp_greedy
    test    eax, 0x80000000
    jnz     .temp_greedy                ; finite negative => greedy
    cmp     edx, 1
    jne     .publish_bad
    jmp     .temp_ok
.temp_greedy:
    test    edx, edx
    jnz     .publish_bad
.temp_ok:

    ; Top-p: finite and in (0,1].
    mov     eax, [r12 + 192]
    test    eax, 0x80000000
    jnz     .publish_bad
    mov     edx, eax
    shr     edx, 23
    and     edx, 0xff
    cmp     edx, 0xff
    je      .publish_bad
    test    eax, eax
    jz      .publish_bad
    cmp     eax, 0x3f800000
    ja      .publish_bad
    mov     [rsp + 40], eax             ; top-p bits

    cmp     dword [r12 + 200], 1        ; xorshift64* ABI
    jne     .publish_bad
    mov     rax, [r12 + 204]
    test    rax, rax
    jz      .publish_bad
    mov     [rsp + 48], rax             ; exact PRNG state

    ; Reserved bytes must remain zero (decoder also enforces this).
    lea     rsi, [r12 + 212]
    mov     ecx, 12
.reserved_lp:
    cmp     byte [rsi], 0
    jne     .publish_bad
    inc     rsi
    dec     ecx
    jnz     .reserved_lp

    ; Compute physical tensor bytes with checked arithmetic, then align each
    ; K/V stride to 64 bytes exactly as model_init's original arena allocator.
    mov     eax, [r12 + 160]
    mov     ecx, [r12 + 164]
    imul    rax, rcx
    jo      .publish_overflow
    mov     ecx, [r12 + 168]
    imul    rax, rcx
    jo      .publish_overflow
    mov     ecx, [r12 + 172]
    imul    rax, rcx
    jo      .publish_overflow
    imul    rax, 4
    jo      .publish_overflow
    add     rax, 63
    jo      .publish_overflow
    and     rax, -64
    cmp     rax, r15
    jne     .publish_bad
    imul    rax, 2
    jo      .publish_overflow
    cmp     rax, r14
    jne     .publish_bad

    ; Candidate mapping must be page-aligned, internally consistent, and
    ; disjoint from all currently live mappings.
    test    r13, r13
    jz      .publish_bad
    test    r13, 4095
    jnz     .publish_bad
    test    r14, r14
    jz      .publish_bad
    cmp     r8, r13
    jne     .publish_bad
    mov     rax, r13
    add     rax, r15
    jc      .publish_overflow
    cmp     r9, rax
    jne     .publish_bad
    mov     rax, r13
    add     rax, r14
    jc      .publish_overflow
    mov     [rsp + 0], rax              ; candidate mapping end

    CHECK_NO_OVERLAP CTX_ARENA_BASE, CTX_ARENA_SIZE
    CHECK_NO_OVERLAP CTX_MMAP_BASE, CTX_MMAP_SIZE
    CHECK_NO_OVERLAP CTX_KV_MAPPING_BASE, CTX_KV_MAPPING_SIZE
    CHECK_NO_OVERLAP CTX_KV_RETIRED_BASE, CTX_KV_RETIRED_SIZE

    ; Active and retired owners must be valid, disjoint ranges themselves.
    mov     rax, [rbx + CTX_KV_MAPPING_BASE]
    mov     rcx, [rbx + CTX_KV_MAPPING_SIZE]
    mov     rdx, [rbx + CTX_KV_RETIRED_BASE]
    mov     rsi, [rbx + CTX_KV_RETIRED_SIZE]
    test    rax, rax
    jz      .active_owner_empty
    test    rcx, rcx
    jz      .publish_bad
    test    rdx, rdx
    jz      .owners_disjoint
    test    rsi, rsi
    jz      .publish_bad
    mov     r8, rax
    add     r8, rcx
    jc      .publish_overflow
    mov     r9, rdx
    add     r9, rsi
    jc      .publish_overflow
    cmp     rax, r9
    jae     .owners_disjoint
    cmp     rdx, r8
    jae     .owners_disjoint
    jmp     .publish_bad
.active_owner_empty:
    test    rcx, rcx
    jnz     .publish_bad
    test    rdx, rdx
    jz      .owners_disjoint
    test    rsi, rsi
    jz      .publish_bad
.owners_disjoint:

    ; Preserve old owner, then publish pointers and all mutable session state.
    mov     rax, [rbx + CTX_KV_MAPPING_BASE]
    mov     [rsp + 8], rax
    mov     rax, [rbx + CTX_KV_MAPPING_SIZE]
    mov     [rsp + 16], rax
    ; Empty old mapping is allowed only as (0,0).
    cmp     qword [rsp + 8], 0
    jne     .old_owner_nonzero
    cmp     qword [rsp + 16], 0
    jne     .publish_bad
    jmp     .old_owner_validated
.old_owner_nonzero:
    cmp     qword [rsp + 16], 0
    je      .publish_bad
.old_owner_validated:

    ; Reclaim a previously retired mapping before accepting another restore.
    ; If this still fails, leave the live session and candidate ownership alone.
    mov     rdi, [rbx + CTX_KV_RETIRED_BASE]
    mov     rsi, [rbx + CTX_KV_RETIRED_SIZE]
    test    rdi, rdi
    jz      .retired_empty
    test    rsi, rsi
    jz      .publish_bad
    call    sys_munmap
    test    rax, rax
    js      .publish_busy
    mov     qword [rbx + CTX_KV_RETIRED_BASE], 0
    mov     qword [rbx + CTX_KV_RETIRED_SIZE], 0
    jmp     .publish_live
.retired_empty:
    test    rsi, rsi
    jnz     .publish_bad

.publish_live:
    mov     [rbx + CTX_BUF_K_CACHE], r13
    mov     rax, r13
    add     rax, r15
    mov     [rbx + CTX_BUF_V_CACHE], rax
    mov     [rbx + CTX_KV_MAPPING_BASE], r13
    mov     [rbx + CTX_KV_MAPPING_SIZE], r14

    mov     rax, [rsp + 24]
    mov     [rel g_chat_pos], rax
    mov     eax, [rsp + 32]
    mov     ecx, eax
    and     ecx, 1
    mov     [rel opt_chat], ecx
    shr     eax, 1
    and     eax, 1
    mov     [rel opt_think], eax
    mov     eax, [rsp + 32]
    shr     eax, 2
    and     eax, 1
    mov     [rel opt_raw], eax
    mov     eax, [rsp + 36]
    mov     [rel opt_temp], eax
    mov     eax, [rsp + 40]
    mov     [rel opt_topp], eax
    mov     eax, [rsp + 44]
    mov     [rel opt_max_tok], rax
    mov     rax, [rsp + 48]
    mov     [rel opt_rng], rax

    ; Publication is complete. Reclaim the previous K/V mapping afterwards.
    mov     rdi, [rsp + 8]
    test    rdi, rdi
    jz      .publish_success
    mov     rsi, [rsp + 16]
    call    sys_munmap
    test    rax, rax
    js      .publish_cleanup_warning
.publish_success:
    xor     eax, eax
    jmp     .publish_return
.publish_cleanup_warning:
    ; Preserve ownership of the old mapping for model_free or the next restore.
    mov     rax, [rsp + 8]
    mov     [rbx + CTX_KV_RETIRED_BASE], rax
    mov     rax, [rsp + 16]
    mov     [rbx + CTX_KV_RETIRED_SIZE], rax
    mov     eax, 1                      ; published; old mapping retained for retry

.publish_return:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.publish_bad:
    mov     rax, -EINVAL
    jmp     .publish_return
.publish_stale:
    mov     rax, -ESTALE
    jmp     .publish_return
.publish_overflow:
    mov     rax, -EOVERFLOW
    jmp     .publish_return
.publish_busy:
    mov     rax, -EBUSY
    jmp     .publish_return
