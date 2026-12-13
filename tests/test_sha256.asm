BITS 64
DEFAULT REL

GLOBAL _start
EXTERN sha256_digest

SECTION .text
_start:
    ; Reject null output, null non-empty input, and lengths beyond SHA-256's limit.
    mov     byte [rel fail_code], 1
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    sha256_digest
    cmp     rax, -22
    jne     .fail

    mov     byte [rel fail_code], 2
    xor     edi, edi
    mov     esi, 1
    lea     rdx, [rel digest_out]
    call    sha256_digest
    cmp     rax, -22
    jne     .fail

    mov     byte [rel fail_code], 3
    lea     rdi, [rel input_abc]
    mov     rsi, 0x2000000000000000
    lea     rdx, [rel digest_out]
    call    sha256_digest
    cmp     rax, -22
    jne     .fail

    ; Empty input.
    mov     byte [rel fail_code], 4
    xor     edi, edi
    xor     esi, esi
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_empty]
    call    .compare

    ; "abc".
    mov     byte [rel fail_code], 5
    lea     rdi, [rel input_abc]
    mov     esi, 3
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_abc]
    call    .compare

    ; Padding-boundary vectors (55, 56, 63, 64, 65 bytes).
    mov     byte [rel fail_code], 6
    lea     rdi, [rel input_a55]
    mov     esi, 55
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a55]
    call    .compare

    mov     byte [rel fail_code], 7
    lea     rdi, [rel input_a56]
    mov     esi, 56
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a56]
    call    .compare

    mov     byte [rel fail_code], 8
    lea     rdi, [rel input_a63]
    mov     esi, 63
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a63]
    call    .compare

    mov     byte [rel fail_code], 9
    lea     rdi, [rel input_a64]
    mov     esi, 64
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a64]
    call    .compare

    mov     byte [rel fail_code], 10
    lea     rdi, [rel input_a65]
    mov     esi, 65
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a65]
    call    .compare

    ; Multi-block streaming vector.
    mov     byte [rel fail_code], 11
    lea     rdi, [rel input_a1000]
    mov     esi, 1000
    lea     rdx, [rel digest_out]
    call    sha256_digest
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel expected_a1000]
    call    .compare

    xor     edi, edi
    mov     eax, 60
    syscall

.compare:
    lea     rdi, [rel digest_out]
    mov     ecx, 32
    cld
    repe    cmpsb
    jne     .fail
    ret

 .fail:
    ; Emit the computed digest as hex to make CI failures diagnosable.
    lea     rsi, [rel digest_out]
    lea     rdi, [rel digest_hex]
    lea     rbx, [rel hexchars]
    mov     ecx, 32
.hex_loop:
    movzx   eax, byte [rsi]
    mov     edx, eax
    shr     eax, 4
    and     edx, 15
    mov     al, [rbx + rax]
    mov     [rdi], al
    mov     al, [rbx + rdx]
    mov     [rdi + 1], al
    inc     rsi
    add     rdi, 2
    dec     ecx
    jnz     .hex_loop
    mov     eax, 1
    mov     edi, 2
    lea     rsi, [rel digest_hex]
    mov     edx, 64
    syscall
    movzx   edi, byte [rel fail_code]
    test    edi, edi
    jnz     .fail_exit
    mov     edi, 1
.fail_exit:
    mov     eax, 60
    syscall

SECTION .rodata
expected_empty:
    db 0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14
    db 0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24
    db 0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c
    db 0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
expected_abc:
    db 0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea
    db 0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23
    db 0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c
    db 0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
expected_a55:
    db 0x9f,0x43,0x90,0xf8,0xd3,0x0c,0x2d,0xd9
    db 0x2e,0xc9,0xf0,0x95,0xb6,0x5e,0x2b,0x9a
    db 0xe9,0xb0,0xa9,0x25,0xa5,0x25,0x8e,0x24
    db 0x1c,0x9f,0x1e,0x91,0x0f,0x73,0x43,0x18
expected_a56:
    db 0xb3,0x54,0x39,0xa4,0xac,0x6f,0x09,0x48
    db 0xb6,0xd6,0xf9,0xe3,0xc6,0xaf,0x0f,0x5f
    db 0x59,0x0c,0xe2,0x0f,0x1b,0xde,0x70,0x90
    db 0xef,0x79,0x70,0x68,0x6e,0xc6,0x73,0x8a
expected_a63:
    db 0x7d,0x3e,0x74,0xa0,0x5d,0x7d,0xb1,0x5b
    db 0xce,0x4a,0xd9,0xec,0x06,0x58,0xea,0x98
    db 0xe3,0xf0,0x6e,0xee,0xcf,0x16,0xb4,0xc6
    db 0xff,0xf2,0xda,0x45,0x7d,0xdc,0x2f,0x34
expected_a64:
    db 0xff,0xe0,0x54,0xfe,0x7a,0xe0,0xcb,0x6d
    db 0xc6,0x5c,0x3a,0xf9,0xb6,0x1d,0x52,0x09
    db 0xf4,0x39,0x85,0x1d,0xb4,0x3d,0x0b,0xa5
    db 0x99,0x73,0x37,0xdf,0x15,0x46,0x68,0xeb
expected_a65:
    db 0x63,0x53,0x61,0xc4,0x8b,0xb9,0xea,0xb1
    db 0x41,0x98,0xe7,0x6e,0xa8,0xab,0x7f,0x1a
    db 0x41,0x68,0x5d,0x6a,0xd6,0x2a,0xa9,0x14
    db 0x6d,0x30,0x1d,0x4f,0x17,0xeb,0x0a,0xe0
hexchars: db "0123456789abcdef"
input_abc: db "abc"
input_a55: times 55 db 'a'
input_a56: times 56 db 'a'
input_a63: times 63 db 'a'
input_a64: times 64 db 'a'
input_a65: times 65 db 'a'
input_a1000: times 1000 db 'a'
expected_a1000:
    db 0x41,0xed,0xec,0xe4,0x2d,0x63,0xe8,0xd9
    db 0xbf,0x51,0x5a,0x9b,0xa6,0x93,0x2e,0x1c
    db 0x20,0xcb,0xc9,0xf5,0xa5,0xd1,0x34,0x64
    db 0x5a,0xdb,0x5d,0xb1,0xb9,0x73,0x7e,0xa3

SECTION .bss
alignb 16
digest_out: resb 32
fail_code: resb 1
digest_hex: resb 64
