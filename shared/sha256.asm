; ============================================================================
; sha256.asm — one-shot SHA-256 over an in-memory byte range.
; Pure x86-64 NASM, no libc or external runtime dependencies.
;
; int64 sha256_digest(const void *data, uint64 length, uint8 digest[32])
; SysV ABI: rdi=data, rsi=length, rdx=digest. Returns 0 or -EINVAL.
; ============================================================================
BITS 64
DEFAULT REL

GLOBAL sha256_digest

%macro SHA256_ROUND 9
    ; T1 = h + Sigma1(e) + Ch(e,f,g) + K[i] + W[i]
    mov     eax, %5
    ror     eax, 6
    mov     r10d, eax
    mov     eax, %5
    ror     eax, 11
    xor     r10d, eax
    mov     eax, %5
    ror     eax, 25
    xor     r10d, eax

    mov     eax, %5
    and     eax, %6
    mov     r11d, %5
    not     r11d
    and     r11d, %7
    xor     eax, r11d
    add     r10d, eax
    add     r10d, %8
    add     r10d, [rel sha256_k + %9*4]
    add     r10d, [rsp + %9*4]

    ; T2 = Sigma0(a) + Maj(a,b,c)
    mov     eax, %1
    ror     eax, 2
    mov     r11d, eax
    mov     eax, %1
    ror     eax, 13
    xor     r11d, eax
    mov     eax, %1
    ror     eax, 22
    xor     r11d, eax

    mov     eax, %1
    and     eax, %2
    mov     r15d, %1
    and     r15d, %3
    xor     eax, r15d
    mov     r15d, %2
    and     r15d, %3
    xor     eax, r15d
    add     r11d, eax

    ; Rotate the working variables. Keep T1 intact for both a=T1+T2 and e=d+T1.
    mov     %8, %7
    mov     %7, %6
    mov     %6, %5
    mov     %5, %4
    add     %5, r10d
    mov     %4, %3
    mov     %3, %2
    mov     %2, %1
    mov     %1, r10d
    add     %1, r11d
%endmacro

%macro SHA256_COMPRESS 0
    ; Load the first sixteen message-schedule words as big-endian.
    %assign __sha_i 0
    %rep 16
        mov     eax, [r12 + __sha_i*4]
        bswap   eax
        mov     [rsp + __sha_i*4], eax
        %assign __sha_i __sha_i+1
    %endrep

    ; Expand W[16..63].
    %assign __sha_i 16
    %rep 48
        mov     eax, [rsp + (__sha_i-15)*4]
        mov     edx, eax
        ror     eax, 7
        ror     edx, 18
        xor     eax, edx
        mov     edx, [rsp + (__sha_i-15)*4]
        shr     edx, 3
        xor     eax, edx

        mov     ecx, [rsp + (__sha_i-2)*4]
        mov     edx, ecx
        ror     ecx, 17
        ror     edx, 19
        xor     ecx, edx
        mov     edx, [rsp + (__sha_i-2)*4]
        shr     edx, 10
        xor     ecx, edx

        add     eax, ecx
        add     eax, [rsp + (__sha_i-7)*4]
        add     eax, [rsp + (__sha_i-16)*4]
        mov     [rsp + __sha_i*4], eax
        %assign __sha_i __sha_i+1
    %endrep

    ; Working variables a..h = r8d,r9d,ebx,ebp,ecx,edx,esi,edi.
    mov     r8d,  [rsp + 384]
    mov     r9d,  [rsp + 388]
    mov     ebx,  [rsp + 392]
    mov     ebp,  [rsp + 396]
    mov     ecx,  [rsp + 400]
    mov     edx,  [rsp + 404]
    mov     esi,  [rsp + 408]
    mov     edi,  [rsp + 412]

    %assign __sha_i 0
    %rep 64
        SHA256_ROUND r8d,r9d,ebx,ebp,ecx,edx,esi,edi,__sha_i
        %assign __sha_i __sha_i+1
    %endrep

    ; Add the compressed chunk back into the chaining state.
    add     [rsp + 384], r8d
    add     [rsp + 388], r9d
    add     [rsp + 392], ebx
    add     [rsp + 396], ebp
    add     [rsp + 400], ecx
    add     [rsp + 404], edx
    add     [rsp + 408], esi
    add     [rsp + 412], edi
%endmacro

SECTION .text
sha256_digest:
    test    rdx, rdx
    jz      .invalid
    mov     rax, 0x1fffffffffffffff   ; SHA-256 bit length must fit in uint64
    cmp     rsi, rax
    ja      .invalid
    test    rsi, rsi
    jz      .args_ok
    test    rdi, rdi
    jz      .invalid
.args_ok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 480

    mov     r12, rdi                    ; current input block
    mov     r13, rsi                    ; original byte length
    mov     r14, rdx                    ; output digest

    ; SHA-256 initial chaining state.
    mov     dword [rsp + 384], 0x6a09e667
    mov     dword [rsp + 388], 0xbb67ae85
    mov     dword [rsp + 392], 0x3c6ef372
    mov     dword [rsp + 396], 0xa54ff53a
    mov     dword [rsp + 400], 0x510e527f
    mov     dword [rsp + 404], 0x9b05688c
    mov     dword [rsp + 408], 0x1f83d9ab
    mov     dword [rsp + 412], 0x5be0cd19

    ; Process all complete 64-byte blocks directly from the mapped input.
    mov     r15, r13
    shr     r15, 6
.full_blocks:
    test    r15, r15
    jz      .make_tail
    mov     [rsp + 424], r15           ; compression uses r15d as scratch
    SHA256_COMPRESS
    mov     r15, [rsp + 424]
    add     r12, 64
    dec     r15
    jmp     .full_blocks

.make_tail:
    ; Build one or two final blocks in a zeroed 128-byte stack buffer.
    mov     rcx, r13
    and     ecx, 63
    mov     [rsp + 416], rcx            ; remainder length

    lea     rdi, [rsp + 256]
    xor     eax, eax
    mov     ecx, 32
    cld
    rep     stosd

    mov     rsi, r12
    mov     rcx, [rsp + 416]
    lea     rdi, [rsp + 256]
    rep     movsb
    mov     byte [rdi], 0x80

    ; SHA-256 encodes the original message length in bits, big-endian.
    mov     rax, r13
    shl     rax, 3
    bswap   rax
    cmp     qword [rsp + 416], 56
    jae     .two_tail_blocks
    mov     [rsp + 312], rax            ; tail + 56
    lea     r12, [rsp + 256]
    SHA256_COMPRESS
    jmp     .write_digest

.two_tail_blocks:
    mov     [rsp + 376], rax            ; tail + 120
    lea     r12, [rsp + 256]
    SHA256_COMPRESS
    lea     r12, [rsp + 320]
    SHA256_COMPRESS

.write_digest:
    mov     eax, [rsp + 384]
    bswap   eax
    mov     [r14 + 0], eax
    mov     eax, [rsp + 388]
    bswap   eax
    mov     [r14 + 4], eax
    mov     eax, [rsp + 392]
    bswap   eax
    mov     [r14 + 8], eax
    mov     eax, [rsp + 396]
    bswap   eax
    mov     [r14 + 12], eax
    mov     eax, [rsp + 400]
    bswap   eax
    mov     [r14 + 16], eax
    mov     eax, [rsp + 404]
    bswap   eax
    mov     [r14 + 20], eax
    mov     eax, [rsp + 408]
    bswap   eax
    mov     [r14 + 24], eax
    mov     eax, [rsp + 412]
    bswap   eax
    mov     [r14 + 28], eax

    xor     eax, eax
    add     rsp, 480
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.invalid:
    mov     rax, -22
    ret

SECTION .rodata
align 4
sha256_k:
    dd 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5
    dd 0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5
    dd 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3
    dd 0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174
    dd 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc
    dd 0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da
    dd 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7
    dd 0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967
    dd 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13
    dd 0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85
    dd 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3
    dd 0xd192e819,0xd6990624,0xf40e3585,0x106aa070
    dd 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5
    dd 0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3
    dd 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208
    dd 0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
