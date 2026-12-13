; ============================================================================
; qwen3_identity.asm — lazily compute exact model and tokenizer identities.
;
; int64 qwen3_ensure_runtime_identity(void)
; - Hashes the exact loaded .asmbin bytes [0:HDR_FILE_SIZE].
; - Hashes the packed tokenizer blob [HDR_OFF_TOKENIZER:HDR_OFF_EMBED].
; - Caches both SHA-256 digests in g_ctx; valid flag is published last.
; - No work is done until the restore/capture coordinator calls this function.
; ============================================================================
BITS 64
DEFAULT REL

%include "constants.inc"

EXTERN g_ctx
EXTERN sha256_digest
GLOBAL qwen3_ensure_runtime_identity
GLOBAL qwen3_ensure_model_layout_fingerprint

%define EBADMSG 74
%define EINVAL 22

SECTION .text
qwen3_ensure_runtime_identity:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; 64-byte digest staging + ABI alignment

    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_IDENTITY_VALID]
    test    rax, rax
    jz      .compute
    cmp     rax, 1
    jne     .bad_model
    xor     eax, eax
    jmp     .return

.compute:
    mov     r12, [rbx + CTX_MMAP_BASE]
    mov     r13, [rbx + CTX_MMAP_SIZE]
    test    r12, r12
    jz      .bad_model
    cmp     r13, 128
    jb      .bad_model

    cmp     dword [r12 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .bad_model
    mov     eax, [r12 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .version_ok
    cmp     eax, ASMBIN_VERSION_V2
    jne     .bad_model
.version_ok:
    ; The file identity covers exactly the mapped artifact, with no trailing
    ; bytes and no unverified truncation.
    mov     rax, [r12 + HDR_FILE_SIZE]
    cmp     rax, r13
    jne     .bad_model

    ; Tokenizer identity is the exact packed blob consumed by tokenizer.asm.
    mov     r14, [r12 + HDR_OFF_TOKENIZER]
    mov     r15, [r12 + HDR_OFF_EMBED]
    cmp     r14, 128
    jb      .bad_model
    cmp     r14, r15
    jae     .bad_model
    cmp     r15, r13
    ja      .bad_model

    ; Hash the complete exact .asmbin into private staging.
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rsp]
    call    sha256_digest
    test    rax, rax
    js      .return

    ; Hash the tokenizer section independently.
    mov     rdi, r12
    add     rdi, r14
    jc      .bad_model
    mov     rsi, r15
    sub     rsi, r14
    lea     rdx, [rsp + 32]
    call    sha256_digest
    test    rax, rax
    js      .return

    ; Commit both digests together; validity is the final publication store.
    lea     rsi, [rsp]
    lea     rdi, [rbx + CTX_MODEL_DIGEST]
    mov     ecx, 4
    cld
    rep     movsq

    lea     rsi, [rsp + 32]
    lea     rdi, [rbx + CTX_TOKENIZER_DIGEST]
    mov     ecx, 4
    rep     movsq

    mov     qword [rbx + CTX_IDENTITY_VALID], 1
    xor     eax, eax
    jmp     .return

.bad_model:
    mov     rax, -EBADMSG
.return:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 qwen3_ensure_model_layout_fingerprint(void)
;
; Canonical descriptor:
;   domain[39] = "llm.asm/flashkv/qwen3-fastq8-layout/v1\\0"
;   model_digest[32]
;   LE32(adapter_schema=1, kv_layout_id=1, kv_element_type=1, endian=1,
;        n_layers, n_kv_heads, head_dim, max_seq)
; SHA-256 of the exact 103-byte descriptor is the manifest fingerprint.
; ----------------------------------------------------------------------------
qwen3_ensure_model_layout_fingerprint:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168                    ; descriptor[103] + digest[32] + alignment

    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_LAYOUT_VALID]
    test    rax, rax
    jz      .layout_compute
    cmp     rax, 1
    jne     .layout_bad
    xor     eax, eax
    jmp     .layout_return

.layout_compute:
    call    qwen3_ensure_runtime_identity
    test    rax, rax
    js      .layout_return
    cmp     qword [rbx + CTX_IDENTITY_VALID], 1
    jne     .layout_bad

    ; Build the domain-separated canonical descriptor in private staging.
    lea     rsi, [rel qwen3_layout_domain]
    lea     rdi, [rsp]
    mov     ecx, 39
    cld
    rep     movsb

    lea     rsi, [rbx + CTX_MODEL_DIGEST]
    lea     rdi, [rsp + 39]
    mov     ecx, 32
    rep     movsb

    mov     dword [rsp + 71], 1         ; adapter_schema = Qwen3 FAST_Q8=1 v1
    mov     dword [rsp + 75], 1         ; kv_layout_id = head-major v1
    mov     dword [rsp + 79], 1         ; kv_element_type = raw FP32
    mov     dword [rsp + 83], 1         ; little-endian

    ; Geometry is serialized as LE32 only after checked nonzero/u32 validation.
    mov     rax, [rbx + CTX_N_LAYERS]
    test    rax, rax
    jz      .layout_bad
    mov     rdx, rax
    shr     rdx, 32
    test    rdx, rdx
    jnz     .layout_bad
    mov     [rsp + 87], eax

    mov     rax, [rbx + CTX_N_KV_HEADS]
    test    rax, rax
    jz      .layout_bad
    mov     rdx, rax
    shr     rdx, 32
    test    rdx, rdx
    jnz     .layout_bad
    mov     [rsp + 91], eax

    mov     rax, [rbx + CTX_HEAD_DIM]
    test    rax, rax
    jz      .layout_bad
    mov     rdx, rax
    shr     rdx, 32
    test    rdx, rdx
    jnz     .layout_bad
    mov     [rsp + 95], eax

    mov     rax, [rbx + CTX_MAX_SEQ]
    test    rax, rax
    jz      .layout_bad
    mov     rdx, rax
    shr     rdx, 32
    test    rdx, rdx
    jnz     .layout_bad
    mov     [rsp + 99], eax

    ; Hash the exact 103-byte descriptor into private staging.
    lea     rdi, [rsp]
    mov     esi, 103
    lea     rdx, [rsp + 128]
    call    sha256_digest
    test    rax, rax
    js      .layout_return

    ; Publish the fingerprint, then its validity marker.
    lea     rsi, [rsp + 128]
    lea     rdi, [rbx + CTX_LAYOUT_FINGERPRINT]
    mov     ecx, 4
    cld
    rep     movsq
    mov     qword [rbx + CTX_LAYOUT_VALID], 1
    xor     eax, eax
    jmp     .layout_return

.layout_bad:
    mov     rax, -EBADMSG
.layout_return:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

SECTION .rodata
qwen3_layout_domain:
    db "llm.asm/flashkv/qwen3-fastq8-layout/v1", 0
