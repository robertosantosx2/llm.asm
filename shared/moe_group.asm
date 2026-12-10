; ============================================================================
; moe_group.asm — deterministic token-to-expert CSR grouping (M1)
; Pure NASM, SysV x86-64 ABI, no libc, no allocation, no model/runtime coupling.
;
; int moe_group_build(struct moe_group_desc *d)
; rdi = descriptor, eax = status (0 success)
;
; The caller owns all buffers. This routine validates dimensions, capacities,
; pointers and every expert ID before modifying output buffers.
; ============================================================================
%ifndef MOE_GROUP_ASM
%define MOE_GROUP_ASM 1

%define MG_T                 0       ; u64 token count
%define MG_K                 8       ; u64 selected experts per token
%define MG_E                 16      ; u64 total expert count
%define MG_ROUTE_IDS         24      ; ptr to T*K u32 expert IDs, token-major
%define MG_COUNTS            32      ; ptr to E u64 counts
%define MG_OFFSETS           40      ; ptr to E+1 u64 offsets
%define MG_TOKEN_SLOTS       48      ; ptr to T*K u64 flattened input-slot IDs
%define MG_COUNTS_CAP        56      ; number of u64 entries available
%define MG_OFFSETS_CAP       64      ; number of u64 entries available
%define MG_SLOTS_CAP         72      ; number of u64 entries available
%define MG_STATUS            80      ; u64 status written on return
%define MG_DESC_BYTES        88

%define MG_OK                0
%define MG_ERR_NULL_DESC     1
%define MG_ERR_DIMENSION     2
%define MG_ERR_OVERFLOW      3
%define MG_ERR_CAPACITY      4
%define MG_ERR_NULL_BUFFER   5
%define MG_ERR_EXPERT_ID     6

section .text
global moe_group_build
moe_group_build:
    test    rdi, rdi
    jz      .null_desc

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi

    mov     r12, [rbx + MG_T]
    mov     r13, [rbx + MG_K]
    mov     r14, [rbx + MG_E]
    test    r14, r14
    jz      .dimension
    test    r13, r13
    jz      .dimension

    ; total = T*K, reject overflow.
    mov     rax, r12
    mul     r13
    test    rdx, rdx
    jnz     .overflow
    mov     r15, rax

    ; E+1 must be representable.
    mov     rax, r14
    inc     rax
    jz      .overflow

    ; Check capacities before touching any output.
    cmp     [rbx + MG_COUNTS_CAP], r14
    jb      .capacity
    cmp     [rbx + MG_OFFSETS_CAP], rax
    jb      .capacity
    cmp     [rbx + MG_SLOTS_CAP], r15
    jb      .capacity

    ; Required pointers. Route and slot buffers may be null only for T*K=0.
    cmp     qword [rbx + MG_COUNTS], 0
    je      .null_buffer
    cmp     qword [rbx + MG_OFFSETS], 0
    je      .null_buffer
    test    r15, r15
    jz      .validated
    cmp     qword [rbx + MG_ROUTE_IDS], 0
    je      .null_buffer
    cmp     qword [rbx + MG_TOKEN_SLOTS], 0
    je      .null_buffer

    ; Validate every ID before publishing/clearing outputs.
    mov     rsi, [rbx + MG_ROUTE_IDS]
    xor     r10d, r10d
.validate_ids:
    cmp     r10, r15
    jae     .validated
    mov     eax, [rsi + r10*4]
    cmp     rax, r14
    jae     .expert_id
    inc     r10
    jmp     .validate_ids

.validated:
    mov     rdi, [rbx + MG_COUNTS]
    mov     rcx, r14
    xor     eax, eax
    cld
    rep stosq

    ; Count each flattened routing slot.
    test    r15, r15
    jz      .prefix
    mov     rsi, [rbx + MG_ROUTE_IDS]
    mov     rdi, [rbx + MG_COUNTS]
    xor     r10d, r10d
.count_loop:
    cmp     r10, r15
    jae     .prefix
    mov     eax, [rsi + r10*4]
    inc     qword [rdi + rax*8]
    inc     r10
    jmp     .count_loop

.prefix:
    ; Build exclusive prefix offsets and temporarily turn counts into cursors.
    mov     rdi, [rbx + MG_COUNTS]
    mov     rsi, [rbx + MG_OFFSETS]
    xor     r10d, r10d
    xor     r11d, r11d
    mov     [rsi], r11
.prefix_loop:
    cmp     r10, r14
    jae     .scatter_start
    mov     rax, [rdi + r10*8]
    add     r11, rax
    jc      .overflow_after_clear
    mov     [rsi + r10*8 + 8], r11
    mov     [rdi + r10*8], r11
    sub     [rdi + r10*8], rax
    inc     r10
    jmp     .prefix_loop

.scatter_start:
    ; Stable scatter: iterate original slots in token-major order.
    test    r15, r15
    jz      .restore_counts
    mov     rsi, [rbx + MG_ROUTE_IDS]
    mov     rdi, [rbx + MG_COUNTS]       ; per-expert write cursors
    mov     rbp, [rbx + MG_TOKEN_SLOTS]
    xor     r10d, r10d
.scatter_loop:
    cmp     r10, r15
    jae     .restore_counts
    mov     eax, [rsi + r10*4]
    mov     r11, [rdi + rax*8]
    mov     [rbp + r11*8], r10
    inc     qword [rdi + rax*8]
    inc     r10
    jmp     .scatter_loop

.restore_counts:
    ; Recover counts from adjacent exclusive offsets.
    mov     rdi, [rbx + MG_COUNTS]
    mov     rsi, [rbx + MG_OFFSETS]
    xor     r10d, r10d
.restore_loop:
    cmp     r10, r14
    jae     .success
    mov     rax, [rsi + r10*8 + 8]
    sub     rax, [rsi + r10*8]
    mov     [rdi + r10*8], rax
    inc     r10
    jmp     .restore_loop

.success:
    mov     qword [rbx + MG_STATUS], MG_OK
    xor     eax, eax
    jmp     .return

.dimension:
    mov     eax, MG_ERR_DIMENSION
    jmp     .fail
.overflow:
    mov     eax, MG_ERR_OVERFLOW
    jmp     .fail
.capacity:
    mov     eax, MG_ERR_CAPACITY
    jmp     .fail
.null_buffer:
    mov     eax, MG_ERR_NULL_BUFFER
    jmp     .fail
.expert_id:
    mov     eax, MG_ERR_EXPERT_ID
    jmp     .fail
.overflow_after_clear:
    ; Mathematically unreachable after total=T*K was checked, but fail closed.
    mov     eax, MG_ERR_OVERFLOW
    jmp     .fail
.fail:
    mov     [rbx + MG_STATUS], rax
.return:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.null_desc:
    mov     eax, MG_ERR_NULL_DESC
    ret

%endif
