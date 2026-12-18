bits 64
default rel
%include "constants.inc"
%include "orchestra_commit_abi.inc"

global _start
extern kv_backend_paged_ops
extern kv_paged_bind_scheduler
extern kv_paged_unbind_scheduler

section .rodata
ok: db "PASS paged backend global softmax across physical-page boundary and abort",10
ok_len equ $-ok
fail_text: db "FAIL paged attention output/transaction mismatch",10
fail_text_len equ $-fail_text

expected8: dd 8.0
tolerance: dd 0.001
align 16
abs_mask: dd 0x7fffffff,0x7fffffff,0x7fffffff,0x7fffffff

section .bss
alignb 16
ctx: resb CTX_SIZE
layout: resb kv_layout_size
pool: resq 1
sched_arena: resq 1
q_vec: resd 32
k_vec: resd 32
v_vec: resd 32
att_out: resd 32
att_scores: resd 32

section .data
out_char: db "0"
failmsg: db "::error::paged KV backend test failed at stage "
fail_stage: db "00",10
fail_len equ $-failmsg

section .text
_start:
    mov ebp,1
    ; One layer/head, head_dim=32 FP32, two physical pages, 32-token slot.
    lea rdi,[rel layout]
    mov esi,1
    mov edx,1
    mov ecx,32
    mov r8d,4
    call sb_kv_layout_init
    test rax,rax
    jnz .fail
    lea rdi,[rel layout]
    mov esi,2
    call sb_kv_pool_create
    test rax,rax
    jz .fail
    mov [rel pool],rax
    mov rdi,rax
    mov esi,1
    mov edx,32
    call sb_kv_pool_slots_init
    test rax,rax
    jnz .fail
    ; Create and bind a one-slot scheduler arena for the paged adapter.
    mov edi,2
    mov esi,1
    mov edx,32
    mov ecx,1
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz .fail
    mov [rel sched_arena],rax
    mov rdi,rax
    call kv_paged_bind_scheduler
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    mov edx,32
    xor ecx,ecx
    call sb_admit
    test rax,rax
    jnz .fail
    mov ebp,2

    ; Wire a minimal transformer context to the scheduler-owned pool.
    mov rax,[rel pool]
    mov [rel ctx+CTX_KV_USER],rax
    mov qword [rel ctx+CTX_KV_SLOT],0
    mov qword [rel ctx+CTX_KV_VERSION],0
    mov qword [rel ctx+CTX_N_LAYERS],1
    mov qword [rel ctx+CTX_N_HEADS],1
    mov qword [rel ctx+CTX_N_KV_HEADS],1
    mov qword [rel ctx+CTX_HEAD_DIM],32
    mov qword [rel ctx+CTX_KV_DIM],32
    mov qword [rel ctx+CTX_MAX_SEQ],32
    lea rax,[rel q_vec]
    mov [rel ctx+CTX_BUF_Q],rax
    lea rax,[rel k_vec]
    mov [rel ctx+CTX_BUF_K],rax
    lea rax,[rel v_vec]
    mov [rel ctx+CTX_BUF_V],rax
    lea rax,[rel att_out]
    mov [rel ctx+CTX_BUF_ATT_OUT],rax
    lea rax,[rel att_scores]
    mov [rel ctx+CTX_BUF_ATT_SCR],rax
    mov dword [rel q_vec],0x3f800000
    mov dword [rel q_vec+4],0
    mov dword [rel q_vec+8],0
    mov dword [rel q_vec+12],0
    mov dword [rel k_vec],0
    mov dword [rel k_vec+4],0
    mov dword [rel k_vec+8],0
    mov dword [rel k_vec+12],0

    ; Commit positions 0..16. The first page is physical page 1, the second
    ; page is physical page 0 (free-stack order), forcing fragmented lookup.
    xor r12d,r12d
.token_loop:
    mov eax,r12d
    cvtsi2ss xmm0,eax
    vmovss [rel v_vec],xmm0
    mov dword [rel v_vec+4],0
    mov dword [rel v_vec+8],0
    mov dword [rel v_vec+12],0

    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    mov edx,r12d
    mov ecx,r12d
    call [rel kv_backend_paged_ops+KV_OP_BEGIN]
    test rax,rax
    js .fail
    mov ebp,3

    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    xor edx,edx
    mov ecx,r12d
    call [rel kv_backend_paged_ops+KV_OP_STORE_LAYER]
    test rax,rax
    js .fail
    mov ebp,4

    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    xor edx,edx
    mov ecx,r12d
    mov r8d,1
    mov r9d,0x3f000000             ; 0.5f
    call [rel kv_backend_paged_ops+KV_OP_ATTENTION]
    test rax,rax
    js .fail
    mov ebp,5

    cmp r12d,16
    jne .commit
    movss xmm0,[rel att_out]
    cvttss2si eax,xmm0
    add al,'0'
    mov [rel out_char],al
    mov eax,1
    mov edi,1
    lea rsi,[rel out_char]
    mov edx,1
    syscall
    movss xmm0,[rel att_out]
    subss xmm0,[rel expected8]
    andps xmm0,[rel abs_mask]
    ucomiss xmm0,[rel tolerance]
    ja .fail
    mov ebp,6

.commit:
    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    mov edx,r12d
    call [rel kv_backend_paged_ops+KV_OP_COMMIT]
    test rax,rax
    js .fail
    inc r12d
    cmp r12d,17
    jb .token_loop

    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    cmp eax,17
    jne .fail

    ; Abort a staged token and prove both committed lengths stay at 17.
    mov eax,17
    cvtsi2ss xmm0,eax
    vmovss [rel v_vec],xmm0
    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    mov edx,17
    mov ecx,17
    call [rel kv_backend_paged_ops+KV_OP_BEGIN]
    test rax,rax
    js .fail
    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    xor edx,edx
    mov ecx,17
    call [rel kv_backend_paged_ops+KV_OP_STORE_LAYER]
    test rax,rax
    js .fail
    lea rdi,[rel ctx]
    mov rsi,[rel pool]
    mov edx,17
    call [rel kv_backend_paged_ops+KV_OP_ABORT]
    test rax,rax
    js .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,17
    jne .fail

    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    cmp eax,17
    jne .fail

    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_release
    test rax,rax
    jnz .fail
    call kv_paged_unbind_scheduler
    mov rdi,[rel sched_arena]
    call sb_destroy
    test rax,rax
    jnz .fail

    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    call sb_kv_pool_destroy
    test rax,rax
    jnz .fail

    mov eax,1
    mov edi,1
    lea rsi,[rel ok]
    mov edx,ok_len
    syscall
    xor edi,edi
    jmp .exit

.fail:
    mov eax,1
    mov edi,1
    lea rsi,[rel fail_text]
    mov edx,fail_text_len
    syscall
    mov edi,1
.exit:
    mov eax,60
    syscall

section .note.GNU-stack noalloc noexec progbits
