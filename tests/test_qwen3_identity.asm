BITS 64
DEFAULT REL

%include "constants.inc"

GLOBAL _start
GLOBAL g_ctx
EXTERN qwen3_ensure_runtime_identity
EXTERN qwen3_ensure_model_layout_fingerprint

SECTION .text
_start:
    ; Build a deterministic synthetic .asmbin image (0..255), then write header.
    lea     rdi, [rel model_blob]
    xor     eax, eax
    mov     ecx, 256
.init_blob:
    mov     [rdi], al
    inc     al
    inc     rdi
    loop    .init_blob

    mov     dword [rel model_blob + HDR_MAGIC], ASMBIN_MAGIC
    mov     dword [rel model_blob + HDR_VERSION], ASMBIN_VERSION
    mov     qword [rel model_blob + HDR_OFF_TOKENIZER], 128
    mov     qword [rel model_blob + HDR_OFF_EMBED], 192
    mov     qword [rel model_blob + HDR_FILE_SIZE], 256

    lea     rax, [rel model_blob]
    mov     [rel g_ctx + CTX_MMAP_BASE], rax
    mov     qword [rel g_ctx + CTX_MMAP_SIZE], 256
    mov     qword [rel g_ctx + CTX_IDENTITY_VALID], 0

    ; First call computes both identities and publishes valid last.
    mov     byte [rel fail_code], 1
    call    qwen3_ensure_runtime_identity
    test    rax, rax
    jnz     .fail
    cmp     qword [rel g_ctx + CTX_IDENTITY_VALID], 1
    jne     .fail
    ; The helper must not write past g_ctx into the adjacent mapped artifact.
    cmp     dword [rel model_blob + HDR_MAGIC], ASMBIN_MAGIC
    jne     .fail
    cmp     dword [rel model_blob + HDR_VERSION], ASMBIN_VERSION
    jne     .fail

    lea     rdi, [rel g_ctx + CTX_MODEL_DIGEST]
    lea     rsi, [rel expected_model]
    mov     ecx, 32
    call    .compare

    lea     rdi, [rel g_ctx + CTX_TOKENIZER_DIGEST]
    lea     rsi, [rel expected_tokenizer]
    mov     ecx, 32
    call    .compare

    ; Mutating the mapped artifact must not change an already cached identity.
    mov     byte [rel model_blob + 200], 0xee
    mov     byte [rel fail_code], 2
    call    qwen3_ensure_runtime_identity
    test    rax, rax
    jnz     .fail
    lea     rdi, [rel g_ctx + CTX_MODEL_DIGEST]
    lea     rsi, [rel expected_model]
    mov     ecx, 32
    call    .compare

    ; Geometry-bound model/layout fingerprint (adapter/layout/type/endian IDs = 1).
    mov     qword [rel g_ctx + CTX_N_LAYERS], 36
    mov     qword [rel g_ctx + CTX_N_KV_HEADS], 8
    mov     qword [rel g_ctx + CTX_HEAD_DIM], 128
    mov     qword [rel g_ctx + CTX_MAX_SEQ], 4096
    mov     byte [rel fail_code], 4
    call    qwen3_ensure_model_layout_fingerprint
    test    rax, rax
    jnz     .fail
    cmp     qword [rel g_ctx + CTX_LAYOUT_VALID], 1
    jne     .fail
    lea     rdi, [rel g_ctx + CTX_LAYOUT_FINGERPRINT]
    lea     rsi, [rel expected_layout]
    mov     ecx, 32
    call    .compare

    ; Invalid geometry must preserve the layout-fingerprint sentinel.
    mov     qword [rel g_ctx + CTX_LAYOUT_VALID], 0
    mov     qword [rel g_ctx + CTX_N_LAYERS], 0
    lea     rdi, [rel g_ctx + CTX_LAYOUT_FINGERPRINT]
    mov     eax, 0x5a5a5a5a
    mov     ecx, 8
    cld
    rep     stosd
    mov     byte [rel fail_code], 5
    call    qwen3_ensure_model_layout_fingerprint
    cmp     rax, -74
    jne     .fail
    cmp     qword [rel g_ctx + CTX_LAYOUT_VALID], 0
    jne     .fail
    lea     rsi, [rel g_ctx + CTX_LAYOUT_FINGERPRINT]
    mov     ecx, 32
.layout_sentinel_loop:
    cmp     byte [rsi], 0x5a
    jne     .fail
    inc     rsi
    dec     ecx
    jnz     .layout_sentinel_loop

    ; A failed recomputation must not publish partial digests or validity.
    mov     qword [rel g_ctx + CTX_IDENTITY_VALID], 0
    lea     rdi, [rel g_ctx + CTX_MODEL_DIGEST]
    mov     eax, 0xa5a5a5a5
    mov     ecx, 16
    cld
    rep     stosd
    mov     qword [rel model_blob + HDR_FILE_SIZE], 255
    mov     byte [rel fail_code], 3
    call    qwen3_ensure_runtime_identity
    cmp     rax, -74
    jne     .fail
    cmp     qword [rel g_ctx + CTX_IDENTITY_VALID], 0
    jne     .fail

    lea     rsi, [rel g_ctx + CTX_MODEL_DIGEST]
    mov     ecx, 64
.sentinel_loop:
    cmp     byte [rsi], 0xa5
    jne     .fail
    inc     rsi
    dec     ecx
    jnz     .sentinel_loop

    xor     edi, edi
    mov     eax, 60
    syscall

.compare:
    push    rdi
    push    rsi
    push    rcx
    cld
    repe    cmpsb
    pop     rcx
    pop     rsi
    pop     rdi
    jne     .fail
    ret

.fail:
    movzx   edi, byte [rel fail_code]
    test    edi, edi
    jnz     .fail_exit
    mov     edi, 1
.fail_exit:
    mov     eax, 60
    syscall

SECTION .rodata
expected_model:
    db 0x3e,0x7c,0x73,0x99,0xf3,0xf1,0x88,0xfd
    db 0xf9,0x05,0x29,0x2a,0x08,0x79,0x5a,0x27
    db 0xfe,0x91,0x95,0xfb,0x13,0x9a,0xe1,0xdf
    db 0xbe,0x16,0xe4,0x67,0xe9,0x3a,0x5a,0x74
expected_tokenizer:
    db 0xc3,0x9e,0x13,0xbb,0xb0,0x57,0x26,0xa3
    db 0xc0,0x74,0x7d,0x3c,0xa5,0x4c,0x27,0xe3
    db 0xf8,0x6b,0xc1,0x0a,0x1d,0x37,0x54,0xcd
    db 0x03,0x1b,0xd1,0xca,0x72,0x56,0xc8,0xed
expected_layout:
    db 0x71,0xb8,0x1a,0x56,0xf9,0x7e,0x76,0xf2
    db 0xa6,0xb5,0xea,0x82,0x3a,0x7c,0xef,0x41
    db 0xeb,0xd7,0x07,0xc6,0xbc,0xca,0xd7,0xa6
    db 0x3c,0x39,0xf3,0x08,0xf9,0x8d,0x08,0xbc

SECTION .bss
alignb 16
g_ctx: resb CTX_SIZE
model_blob: resb 256
fail_code: resb 1
