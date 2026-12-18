bits 64
default rel
%include "orchestra_commit_abi.inc"
global _start

section .rodata
ok: db "PASS Orchestra joint publish, rollback, retry and stale-row fencing",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size
pool: resq 1
sched_arena: resq 1
kv_version: resq 1
stale_version: resq 1
work_row: resb work_size
key0: resb 8
val0: resb 8
key1: resb 8
val1: resb 8

section .data
token0: dd 42
token1: dd 43
failmsg: db "::error::Orchestra coordinator regression failed at stage "
fail_stage: db "00",10
fail_len equ $-failmsg

section .text
_start:
    mov ebp,1
    lea rdi,[rel layout]
    mov esi,2
    mov edx,1
    mov ecx,2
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
    mov edx,16
    call sb_kv_pool_slots_init
    test rax,rax
    jnz .fail

    mov edi,2
    mov esi,1
    mov edx,16
    mov ecx,8
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz .fail
    mov [rel sched_arena],rax
    mov byte [rel key0],0x11
    mov byte [rel val0],0x21
    mov byte [rel key1],0x12
    mov byte [rel val1],0x22
    mov ebp,2

    ; First token: both owners stage position zero and publish together.
    mov rdi,[rel sched_arena]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    call sb_admit
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov edx,1
    mov ecx,1
    mov r8d,1
    call sb_plan
    cmp eax,1
    jne .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token0]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel kv_version],rax
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key0]
    lea r9,[rel val0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    lea r8,[rel key1]
    lea r9,[rel val1]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov rdx,[rel pool]
    xor ecx,ecx
    mov r8,[rel kv_version]
    call orchestra_joint_publish
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    cmp eax,1
    jne .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    xor edx,edx
    call sb_token
    cmp eax,42
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,1
    jne .fail
    mov ebp,3

    ; Reset both owners and admit a two-token prompt for failure/rollback tests.
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_release
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    mov edx,2
    xor ecx,ecx
    call sb_admit
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov edx,1
    mov ecx,1
    mov r8d,1
    call sb_plan
    cmp eax,1
    jne .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token1]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel kv_version],rax
    ; Missing layer 1 makes coordinator prepare fail; it must abort both sides.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key0]
    lea r9,[rel val0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov rdx,[rel pool]
    xor ecx,ecx
    mov r8,[rel kv_version]
    call orchestra_joint_publish
    cmp rax,SB_INVALID
    jne .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    test eax,eax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    mov ebp,4

    ; Explicit abort also clears both sides and leaves the work row retryable.
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token1]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel kv_version],rax
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key0]
    lea r9,[rel val0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov rdx,[rel pool]
    xor ecx,ecx
    mov r8,[rel kv_version]
    call orchestra_joint_abort
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    test eax,eax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    mov ebp,5

    ; A reused KV slot generation must not be consumed by an old scheduler row.
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token1]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel stale_version],rax
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_abort
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel kv_version],rax
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov rdx,[rel pool]
    xor ecx,ecx
    mov r8,[rel stale_version]
    call orchestra_joint_publish
    cmp rax,ORCH_INVALID
    jne .fail
    ; The stale coordinator must leave the newer KV transaction untouched.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    cmp rax,SB_INVALID
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_abort
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    test eax,eax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    mov ebp,6

    ; Retry the same row with every layer staged and publish successfully.
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token1]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    mov [rel kv_version],rax
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key0]
    lea r9,[rel val0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    lea r8,[rel key1]
    lea r9,[rel val1]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    mov rdx,[rel pool]
    xor ecx,ecx
    mov r8,[rel kv_version]
    call orchestra_joint_publish
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_length
    cmp eax,1
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,1
    jne .fail
    mov rdi,[rel sched_arena]
    lea rsi,[rel work_row]
    lea rdx,[rel token1]
    xor ecx,ecx
    call sb_prepare_complete
    cmp rax,SB_INVALID
    jne .fail
    mov ebp,6

    mov rdi,[rel sched_arena]
    xor esi,esi
    call sb_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_release
    test rax,rax
    jnz .fail
    mov rdi,[rel sched_arena]
    call sb_destroy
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
    mov eax,ebp
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    add dl,'0'
    mov [rel fail_stage],al
    mov [rel fail_stage+1],dl
    mov eax,1
    mov edi,1
    lea rsi,[rel failmsg]
    mov edx,fail_len
    syscall
    mov edi,1
.exit:
    mov eax,60
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
