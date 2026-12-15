BITS 64
DEFAULT REL

%include "constants.inc"

GLOBAL _start
GLOBAL g_ctx
GLOBAL g_chat_pos
GLOBAL opt_chat
GLOBAL opt_think
GLOBAL opt_raw
GLOBAL opt_temp
GLOBAL opt_topp
GLOBAL opt_max_tok
GLOBAL opt_rng
GLOBAL sys_munmap

EXTERN qwen3_publish_restore

SECTION .text
_start:
    ; Build a valid decoded-envelope fixture and a matching runtime context.
    lea     rdi, [rel meta]
    xor     eax, eax
    mov     ecx, 56
    cld
    rep     stosd

    mov     rax, 0x314d533351564b46
    mov     [rel meta + 0], rax
    mov     word [rel meta + 8], 1
    mov     word [rel meta + 10], 0
    mov     word [rel meta + 12], 224
    mov     word [rel meta + 14], 224
    mov     qword [rel meta + 24], 1
    mov     qword [rel meta + 32], 2
    mov     qword [rel meta + 40], 1

    lea     rdi, [rel g_ctx + CTX_LAYOUT_FINGERPRINT]
    mov     eax, 0x11111111
    mov     ecx, 8
    rep     stosd
    lea     rdi, [rel meta + 48]
    mov     ecx, 8
    rep     stosd

    lea     rdi, [rel g_ctx + CTX_MODEL_DIGEST]
    mov     eax, 0x22222222
    mov     ecx, 8
    rep     stosd
    lea     rdi, [rel meta + 80]
    mov     ecx, 8
    rep     stosd

    lea     rdi, [rel g_ctx + CTX_TOKENIZER_DIGEST]
    mov     eax, 0x33333333
    mov     ecx, 8
    rep     stosd
    lea     rdi, [rel meta + 112]
    mov     ecx, 8
    rep     stosd

    mov     qword [rel g_ctx + CTX_IDENTITY_VALID], 1
    mov     qword [rel g_ctx + CTX_LAYOUT_VALID], 1

    mov     dword [rel meta + 144], 1
    mov     dword [rel meta + 148], 1
    mov     dword [rel meta + 152], 1
    mov     dword [rel meta + 156], 1
    mov     dword [rel meta + 160], 1
    mov     dword [rel meta + 164], 1
    mov     dword [rel meta + 168], 1
    mov     dword [rel meta + 172], 1
    mov     dword [rel meta + 176], 1
    mov     dword [rel meta + 180], 4
    mov     dword [rel meta + 184], 3       ; opt_chat=1, opt_think=1
    mov     dword [rel meta + 188], 0       ; greedy +0 temperature
    mov     dword [rel meta + 192], 0x3f800000
    mov     dword [rel meta + 196], 0
    mov     dword [rel meta + 200], 1
    mov     qword [rel meta + 204], 42

    mov     qword [rel g_ctx + CTX_N_LAYERS], 1
    mov     qword [rel g_ctx + CTX_N_KV_HEADS], 1
    mov     qword [rel g_ctx + CTX_HEAD_DIM], 1
    mov     qword [rel g_ctx + CTX_MAX_SEQ], 1
    mov     qword [rel g_ctx + CTX_KV_DIM], 1

    lea     rax, [rel scratch_area]
    mov     [rel g_ctx + CTX_ARENA_BASE], rax
    mov     qword [rel g_ctx + CTX_ARENA_SIZE], 64
    lea     rax, [rel model_area]
    mov     [rel g_ctx + CTX_MMAP_BASE], rax
    mov     qword [rel g_ctx + CTX_MMAP_SIZE], 256

    lea     rax, [rel old_map]
    mov     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    mov     qword [rel g_ctx + CTX_KV_MAPPING_SIZE], 128
    mov     [rel g_ctx + CTX_BUF_K_CACHE], rax
    lea     rdx, [rax + 64]
    mov     [rel g_ctx + CTX_BUF_V_CACHE], rdx

    ; Seed live session values with sentinels.
    mov     qword [rel g_chat_pos], 7
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 1
    mov     dword [rel opt_temp], 0x3f000000
    mov     dword [rel opt_topp], 0x3f000000
    mov     qword [rel opt_max_tok], 77
    mov     qword [rel opt_rng], 99
    mov     qword [rel munmap_calls], 0

    ; Candidate config: one layer/head/element, one position, padded stride64.
    lea     rax, [rel candidate_map1]
    mov     [rel cfg + 0], rax
    mov     qword [rel cfg + 8], 128
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     qword [rel cfg + 32], 64
    lea     rdx, [rel meta]
    mov     [rel cfg + 40], rdx
    mov     qword [rel cfg + 48], 224
    mov     qword [rel cfg + 56], 0

    mov     byte [rel fail_code], 1
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    test    rax, rax
    jnz     .fail

    ; New mapping ownership and every session global must be installed.
    lea     rax, [rel candidate_map1]
    cmp     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    jne     .fail
    cmp     [rel g_ctx + CTX_BUF_K_CACHE], rax
    jne     .fail
    lea     rdx, [rax + 64]
    cmp     [rel g_ctx + CTX_BUF_V_CACHE], rdx
    jne     .fail
    cmp     qword [rel g_ctx + CTX_KV_MAPPING_SIZE], 128
    jne     .fail
    cmp     qword [rel g_chat_pos], 1
    jne     .fail
    cmp     dword [rel opt_chat], 1
    jne     .fail
    cmp     dword [rel opt_think], 1
    jne     .fail
    cmp     dword [rel opt_raw], 0
    jne     .fail
    cmp     dword [rel opt_temp], 0
    jne     .fail
    cmp     dword [rel opt_topp], 0x3f800000
    jne     .fail
    cmp     qword [rel opt_max_tok], 4
    jne     .fail
    cmp     qword [rel opt_rng], 42
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail
    lea     rax, [rel old_map]
    cmp     [rel last_unmap_base], rax
    jne     .fail
    cmp     qword [rel last_unmap_size], 128
    jne     .fail

    ; Snapshot live values; a metadata identity mismatch must not publish.
    mov     qword [rel g_chat_pos], 77
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 1
    mov     dword [rel opt_temp], 0x3f000000
    mov     dword [rel opt_topp], 0x3f000000
    mov     qword [rel opt_max_tok], 77
    mov     qword [rel opt_rng], 99

    lea     rax, [rel candidate_map2]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     byte [rel meta + 80], 0xff      ; stale model digest
    mov     byte [rel fail_code], 2
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -116
    jne     .fail

    lea     rax, [rel candidate_map1]
    cmp     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    jne     .fail
    cmp     [rel g_ctx + CTX_BUF_K_CACHE], rax
    jne     .fail
    lea     rdx, [rax + 64]
    cmp     [rel g_ctx + CTX_BUF_V_CACHE], rdx
    jne     .fail
    cmp     qword [rel g_ctx + CTX_KV_MAPPING_SIZE], 128
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     dword [rel opt_chat], 0
    jne     .fail
    cmp     dword [rel opt_think], 0
    jne     .fail
    cmp     dword [rel opt_raw], 1
    jne     .fail
    cmp     dword [rel opt_temp], 0x3f000000
    jne     .fail
    cmp     dword [rel opt_topp], 0x3f000000
    jne     .fail
    cmp     qword [rel opt_max_tok], 77
    jne     .fail
    cmp     qword [rel opt_rng], 99
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail

    ; Restore the matching model identity before testing independent zero fields.
    mov     byte [rel meta + 80], 0x22

    ; The 128-bit session ID is one field: reject only when both halves are zero.
    mov     qword [rel meta + 24], 0
    mov     qword [rel meta + 32], 0
    mov     byte [rel fail_code], 12
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -22
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail
    mov     qword [rel meta + 24], 1
    mov     qword [rel meta + 32], 2

    ; Generation is a separate u64 and must be nonzero.
    mov     qword [rel meta + 40], 0
    mov     byte [rel fail_code], 13
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -22
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail
    mov     qword [rel meta + 40], 1

    ; Invalid context position is also rejected before any publication.
    mov     byte [rel meta + 80], 0x22
    mov     dword [rel meta + 176], 2
    mov     byte [rel fail_code], 3
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -22
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail

    ; Generation limit must fit the fixed runtime token buffer.
    mov     dword [rel meta + 176], 1
    mov     dword [rel meta + 180], 8193
    mov     byte [rel fail_code], 4
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -22
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     qword [rel munmap_calls], 1
    jne     .fail

    ; The metadata codec preserves -0.0 as greedy; publication must do so too.
    mov     dword [rel meta + 180], 4
    mov     dword [rel meta + 188], 0x80000000
    mov     dword [rel meta + 196], 0
    lea     rax, [rel candidate_map2]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     byte [rel fail_code], 5
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    test    rax, rax
    jnz     .fail
    cmp     dword [rel opt_temp], 0x80000000
    jne     .fail
    cmp     qword [rel munmap_calls], 2
    jne     .fail

    ; Finite negative temperature is also greedy and must retain exact bits.
    mov     dword [rel meta + 188], 0xbfc00000
    lea     rax, [rel candidate_map1]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     byte [rel fail_code], 6
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    test    rax, rax
    jnz     .fail
    cmp     dword [rel opt_temp], 0xbfc00000
    jne     .fail
    cmp     qword [rel munmap_calls], 3
    jne     .fail

    ; Positive temperature remains sampling and is restored bit-exactly.
    mov     dword [rel meta + 188], 0x3f000000
    mov     dword [rel meta + 196], 1
    lea     rax, [rel candidate_map2]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     byte [rel fail_code], 7
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    test    rax, rax
    jnz     .fail
    cmp     dword [rel opt_temp], 0x3f000000
    jne     .fail
    cmp     qword [rel munmap_calls], 4
    jne     .fail

    ; A positive temperature with greedy mode is rejected without publication.
    mov     dword [rel meta + 196], 0
    mov     qword [rel g_chat_pos], 77
    mov     byte [rel fail_code], 8
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -22
    jne     .fail
    cmp     qword [rel g_chat_pos], 77
    jne     .fail
    cmp     qword [rel munmap_calls], 4
    jne     .fail

    ; If post-publish unmap fails, the old owner must remain reachable.
    mov     dword [rel meta + 196], 1
    lea     rax, [rel candidate_map1]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     qword [rel fail_unmap], 1
    mov     byte [rel fail_code], 9
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, 1
    jne     .fail
    lea     rax, [rel candidate_map1]
    cmp     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    jne     .fail
    lea     rax, [rel candidate_map2]
    cmp     [rel g_ctx + CTX_KV_RETIRED_BASE], rax
    jne     .fail
    cmp     qword [rel g_ctx + CTX_KV_RETIRED_SIZE], 128
    jne     .fail
    cmp     qword [rel munmap_calls], 5
    jne     .fail

    ; A second restore is refused while the retired owner still cannot be freed.
    lea     rax, [rel candidate_map3]
    mov     [rel cfg + 0], rax
    mov     [rel cfg + 16], rax
    lea     rdx, [rax + 64]
    mov     [rel cfg + 24], rdx
    mov     byte [rel fail_code], 10
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    cmp     rax, -16
    jne     .fail
    lea     rax, [rel candidate_map1]
    cmp     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    jne     .fail
    lea     rax, [rel candidate_map2]
    cmp     [rel g_ctx + CTX_KV_RETIRED_BASE], rax
    jne     .fail
    cmp     qword [rel munmap_calls], 6
    jne     .fail

    ; Once cleanup succeeds, the next publication can proceed and clears the retired owner.
    mov     qword [rel fail_unmap], 0
    mov     byte [rel fail_code], 11
    lea     rdi, [rel cfg]
    call    qwen3_publish_restore
    test    rax, rax
    jnz     .fail
    lea     rax, [rel candidate_map3]
    cmp     [rel g_ctx + CTX_KV_MAPPING_BASE], rax
    jne     .fail
    cmp     qword [rel g_ctx + CTX_KV_RETIRED_BASE], 0
    jne     .fail
    cmp     qword [rel g_ctx + CTX_KV_RETIRED_SIZE], 0
    jne     .fail
    cmp     qword [rel munmap_calls], 8
    jne     .fail

    xor     edi, edi
    mov     eax, 60
    syscall

.fail:
    movzx   edi, byte [rel fail_code]
    test    edi, edi
    jnz     .fail_exit
    mov     edi, 1
.fail_exit:
    mov     eax, 60
    syscall

; Stub: record release attempts without unmapping static test storage.
sys_munmap:
    inc     qword [rel munmap_calls]
    mov     [rel last_unmap_base], rdi
    mov     [rel last_unmap_size], rsi
    cmp     qword [rel fail_unmap], 0
    jne     .unmap_fail
    xor     eax, eax
    ret
.unmap_fail:
    mov     rax, -5
    ret

SECTION .bss
alignb 16
g_ctx: resb CTX_SIZE
g_chat_pos: resq 1
opt_chat: resd 1
opt_think: resd 1
opt_raw: resd 1
opt_temp: resd 1
opt_topp: resd 1
opt_max_tok: resq 1
opt_rng: resq 1
cfg: resb 64
meta: resb 224
munmap_calls: resq 1
last_unmap_base: resq 1
last_unmap_size: resq 1
fail_unmap: resq 1
alignb 4096
old_map: resb 128
alignb 4096
candidate_map1: resb 128
alignb 4096
candidate_map2: resb 128
alignb 4096
candidate_map3: resb 128
scratch_area: resb 64
model_area: resb 256
fail_code: resb 1
