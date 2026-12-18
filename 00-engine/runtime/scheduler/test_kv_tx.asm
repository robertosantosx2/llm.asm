bits 64
default rel
%include "kv_tx_abi.inc"
global _start

section .rodata
ok: db "PASS all-layer KV token staging, staged spans, commit and abort fencing",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size
pool: resq 1
gen: resq 1
span: resb kv_span_size
key_layer0: resb 32
v0: resb 32
key_layer1: resb 32
v1: resb 32

section .data
failmsg: db "::error::structured KV transaction regression failed at stage "
fail_stage: db "00",10
fail_len equ $-failmsg

section .text
_start:
    mov ebp,1
    ; Two layers, two KV heads, head_dim=4, FP32.
    lea rdi,[rel layout]
    mov esi,2
    mov edx,2
    mov ecx,4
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
    mov ebp,2

    ; Each source contains two contiguous head vectors (16 bytes each).
    mov byte [rel key_layer0],0xA1
    mov byte [rel key_layer0+16],0xA2
    mov byte [rel v0],0xC1
    mov byte [rel v0+16],0xC2
    mov byte [rel key_layer1],0xB1
    mov byte [rel key_layer1+16],0xB2
    mov byte [rel v1],0xD1
    mov byte [rel v1+16],0xD2

    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    ; First allocation is the last entry in the initial free stack (physical page 1).
    mov rax,[rel pool]
    mov r10,[rax+kv_pool.generations]
    mov rdx,[r10+8]
    mov [rel gen],rdx
    mov ebp,3

    ; A second begin and the legacy direct-length fence must reject an active tx.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    cmp rax,SB_INVALID
    jne .fail
    mov ebp,31
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_commit_length
    cmp rax,SB_INVALID
    jne .fail
    mov ebp,32

    ; Layer 0 becomes readable only after both of its K and V head vectors land.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov ebp,33
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    mov r8d,PKV_K
    lea r9,[rel span]
    call sb_kv_slot_tx_span
    cmp rax,SB_INVALID
    je .fail
    cmp dword [rel span+kv_span.token_count],1
    jne .fail
    cmp dword [rel span+kv_span.plane],PKV_K
    jne .fail
    cmp qword [rel span+kv_span.byte_length],16
    jne .fail
    mov ebp,34
    mov rdi,[rel pool]
    mov esi,1
    mov rdx,[rel gen]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax+256],0xA2
    jne .fail
    mov ebp,35

    ; A layer not yet staged is not addressable; duplicate stage is rejected.
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    mov r8d,PKV_V
    lea r9,[rel span]
    call sb_kv_slot_tx_span
    cmp rax,SB_INVALID
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    cmp rax,SB_INVALID
    jne .fail
    mov ebp,4

    ; Stage layer 1 and verify the second layer's V head 0 byte offset.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    lea r8,[rel key_layer1]
    lea r9,[rel v1]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    mov r8d,PKV_V
    lea r9,[rel span]
    call sb_kv_slot_tx_span
    test rax,rax
    jnz .fail
    cmp dword [rel span+kv_span.token_count],1
    jne .fail
    mov rdi,[rel pool]
    mov esi,1
    mov rdx,[rel gen]
    mov ecx,PKV_V
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax+512],0xD1
    jne .fail

    ; Prepare freezes the complete token without publishing committed length.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_prepare_commit
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    ; A prepared transaction rejects further layer writes.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    cmp rax,SB_INVALID
    jne .fail
    ; Abort is legal after prepare and still leaves the committed prefix empty.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_abort
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    ; Retry and use the explicit prepare/publish pair.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    mov ecx,1
    lea r8,[rel key_layer1]
    lea r9,[rel v1]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_prepare_commit
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    test eax,eax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    call sb_kv_slot_publish_commit
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,1
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    mov r8d,PKV_K
    lea r9,[rel span]
    call sb_kv_slot_tx_span
    cmp rax,SB_INVALID
    jne .fail
    mov ebp,5

    ; Partial layer work cannot commit. Abort preserves length and clears staged flags.
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_commit
    cmp rax,SB_INVALID
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_abort
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,1
    jne .fail
    mov ebp,6

    ; Retry at the same position; begin cleared the old bitmap and permits a full commit.
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_begin
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    xor ecx,ecx
    lea r8,[rel key_layer0]
    lea r9,[rel v0]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    mov ecx,1
    lea r8,[rel key_layer1]
    lea r9,[rel v1]
    call sb_kv_slot_stage_layer
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    call sb_kv_slot_commit
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,2
    jne .fail
    mov ebp,7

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

section .note.GNU-stack noalloc noexec progbits
