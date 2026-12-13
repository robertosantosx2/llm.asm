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
