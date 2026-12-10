; ============================================================================
; M1 CSR grouping unit test — Linux x86-64, no libc.
; ============================================================================
%define MG_T                 0
%define MG_K                 8
%define MG_E                 16
%define MG_ROUTE_IDS         24
%define MG_COUNTS            32
%define MG_OFFSETS           40
%define MG_TOKEN_SLOTS       48
%define MG_COUNTS_CAP        56
%define MG_OFFSETS_CAP       64
%define MG_SLOTS_CAP         72
%define MG_STATUS            80

%define MG_ERR_DIMENSION     2
%define MG_ERR_OVERFLOW      3
%define MG_ERR_CAPACITY      4
%define MG_ERR_EXPERT_ID     6

section .text
global _start
extern moe_group_build
_start:
    ; Baseline: deterministic stable scatter.
    lea     rdi, [rel desc]
    call    moe_group_build
    test    eax, eax
    jnz     .fail

    cmp     qword [rel counts + 0], 2
    jne     .fail
    cmp     qword [rel counts + 8], 1
    jne     .fail
    cmp     qword [rel counts + 16], 3
    jne     .fail
    cmp     qword [rel offsets + 0], 0
    jne     .fail
    cmp     qword [rel offsets + 8], 2
    jne     .fail
    cmp     qword [rel offsets + 16], 3
    jne     .fail
    cmp     qword [rel offsets + 24], 6
    jne     .fail
    ; Expert 0 -> [1,4], expert 1 -> [3], expert 2 -> [0,2,5].
    cmp     qword [rel slots + 0], 1
    jne     .fail
    cmp     qword [rel slots + 8], 4
    jne     .fail
    cmp     qword [rel slots + 16], 3
    jne     .fail
    cmp     qword [rel slots + 24], 0
    jne     .fail
    cmp     qword [rel slots + 32], 2
    jne     .fail
    cmp     qword [rel slots + 40], 5
    jne     .fail

    ; Duplicate expert IDs in one token remain distinct flattened slots.
    mov     qword [rel desc + MG_T], 1
    mov     qword [rel desc + MG_K], 2
    mov     dword [rel routes], 1
    mov     dword [rel routes + 4], 1
    lea     rdi, [rel desc]
    call    moe_group_build
    test    eax, eax
    jnz     .fail
    cmp     qword [rel counts + 0], 0
    jne     .fail
    cmp     qword [rel counts + 8], 2
    jne     .fail
    cmp     qword [rel counts + 16], 0
    jne     .fail
    cmp     qword [rel offsets + 0], 0
    jne     .fail
    cmp     qword [rel offsets + 8], 0
    jne     .fail
    cmp     qword [rel offsets + 16], 2
    jne     .fail
    cmp     qword [rel offsets + 24], 2
    jne     .fail
    cmp     qword [rel slots + 0], 0
    jne     .fail
    cmp     qword [rel slots + 8], 1
    jne     .fail

    ; T=0 accepts null route/slot pointers and emits empty CSR.
    mov     qword [rel desc + MG_T], 0
    mov     qword [rel desc + MG_ROUTE_IDS], 0
    mov     qword [rel desc + MG_TOKEN_SLOTS], 0
    lea     rdi, [rel desc]
    call    moe_group_build
    test    eax, eax
    jnz     .fail
    cmp     qword [rel counts + 0], 0
    jne     .fail
    cmp     qword [rel counts + 8], 0
    jne     .fail
    cmp     qword [rel counts + 16], 0
    jne     .fail
    cmp     qword [rel offsets + 0], 0
    jne     .fail
    cmp     qword [rel offsets + 8], 0
    jne     .fail
    cmp     qword [rel offsets + 16], 0
    jne     .fail
    cmp     qword [rel offsets + 24], 0
    jne     .fail

    ; Insufficient capacity fails before touching any output buffer.
    mov     qword [rel desc + MG_T], 3
    mov     qword [rel desc + MG_ROUTE_IDS], routes
    mov     qword [rel desc + MG_TOKEN_SLOTS], slots
    mov     qword [rel desc + MG_COUNTS_CAP], 2
    mov     qword [rel counts], 0x11111111
    mov     qword [rel offsets], 0x22222222
    mov     qword [rel slots], 0x33333333
    lea     rdi, [rel desc]
    call    moe_group_build
    cmp     eax, MG_ERR_CAPACITY
    jne     .fail
    cmp     qword [rel counts], 0x11111111
    jne     .fail
    cmp     qword [rel offsets], 0x22222222
    jne     .fail
    cmp     qword [rel slots], 0x33333333
    jne     .fail
    mov     qword [rel desc + MG_COUNTS_CAP], 3

    ; T*K overflow is rejected before buffers are accessed.
    mov     qword [rel desc + MG_T], 0xffffffffffffffff
    mov     qword [rel desc + MG_K], 2
    lea     rdi, [rel desc]
    call    moe_group_build
    cmp     eax, MG_ERR_OVERFLOW
    jne     .fail

    ; E+1 overflow is independently rejected.
    mov     qword [rel desc + MG_T], 0
    mov     qword [rel desc + MG_K], 1
    mov     qword [rel desc + MG_E], 0xffffffffffffffff
    lea     rdi, [rel desc]
    call    moe_group_build
    cmp     eax, MG_ERR_OVERFLOW
    jne     .fail

    ; K=0 is an invalid dimension.
    mov     qword [rel desc + MG_E], 3
    mov     qword [rel desc + MG_K], 0
    lea     rdi, [rel desc]
    call    moe_group_build
    cmp     eax, MG_ERR_DIMENSION
    jne     .fail

    ; Invalid expert ID must fail before modifying any output buffer.
    mov     qword [rel desc + MG_T], 3
    mov     qword [rel desc + MG_K], 2
    mov     dword [rel routes], 3
    mov     qword [rel counts], 0x11111111
    mov     qword [rel offsets], 0x22222222
    mov     qword [rel slots], 0x33333333
    lea     rdi, [rel desc]
    call    moe_group_build
    cmp     eax, MG_ERR_EXPERT_ID
    jne     .fail
    cmp     qword [rel counts], 0x11111111
    jne     .fail
    cmp     qword [rel offsets], 0x22222222
    jne     .fail
    cmp     qword [rel slots], 0x33333333
    jne     .fail

    xor     edi, edi
    jmp     .exit
.fail:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

section .data
align 8
desc:
    dq 3                          ; T
    dq 2                          ; K
    dq 3                          ; E
    dq routes
    dq counts
    dq offsets
    dq slots
    dq 3                          ; counts capacity
    dq 4                          ; offsets capacity
    dq 6                          ; slots capacity
    dq 0                          ; status

routes:  dd 2, 0, 2, 1, 0, 2
align 8
counts:  dq 0, 0, 0
offsets: dq 0, 0, 0, 0
slots:   dq 0, 0, 0, 0, 0, 0
