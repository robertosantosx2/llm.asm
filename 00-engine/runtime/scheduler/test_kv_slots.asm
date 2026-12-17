bits 64
default rel
%include "kv_slots_abi.inc"
global _start

section .rodata
ok: db "PASS structured KV logical slots, fragmented maps, clone, COW and truncate",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size
pool: resq 1
g0: resq 1
g1: resq 1
g2: resq 1
g3: resq 1
g4: resq 1
g5: resq 1

section .data
failmsg: db "::error::structured KV slot regression failed at stage "
fail_stage: db "00",10
fail_len equ $-failmsg

section .text
_start:
    mov ebp,1
    lea rdi,[rel layout]
    mov esi,2
    mov edx,2
    mov ecx,4
    mov r8d,4
    call sb_kv_layout_init
    test rax,rax
    jnz .fail
    lea rdi,[rel layout]
    mov esi,4
    call sb_kv_pool_create
    test rax,rax
    jz .fail
    mov [rel pool],rax
    mov ebp,2
    mov rdi,rax
    mov esi,3
    mov edx,48
    call sb_kv_pool_slots_init
    test rax,rax
    jnz .fail
    mov ebp,3

    ; Reserve logical pages in non-adjacent order; physical IDs are allocator-local.
    mov rdi,[rel pool]
    xor esi,esi
    xor edx,edx
    lea rcx,[rel g0]
    call sb_kv_slot_reserve_page
    test rax,rax
    js .fail
    mov r12d,eax
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,2
    lea rcx,[rel g2]
    call sb_kv_slot_reserve_page
    test rax,rax
    js .fail
    mov r13d,eax
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,1
    lea rcx,[rel g1]
    call sb_kv_slot_reserve_page
    test rax,rax
    js .fail
    mov r14d,eax
    cmp r12d,r13d
    je .fail
    cmp r12d,r14d
    je .fail
    cmp r13d,r14d
    je .fail
    mov ebp,4

    ; Seed both planes on the first logical page.
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel g0]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    mov byte [rax],0x11
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel g0]
    mov ecx,1
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    mov byte [rax],0x22

    ; Commit 33 positions only after all three logical pages exist.
    mov rdi,[rel pool]
    xor esi,esi
    mov edx,33
    call sb_kv_slot_commit_length
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_length
    cmp eax,33
    jne .fail
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_version
    cmp rax,1
    jne .fail
    mov ebp,5

    ; Clone a 33-token prefix into slot 1; source and destination share all pages.
    mov rdi,[rel pool]
    mov esi,1
    xor edx,edx
    mov ecx,33
    call sb_kv_slot_clone
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,1
    call sb_kv_slot_length
    cmp eax,33
    jne .fail
    mov ebp,6

    ; A write reservation on shared logical page 0 must COW both K and V.
    mov rdi,[rel pool]
    mov esi,1
    xor edx,edx
    lea rcx,[rel g3]
    call sb_kv_slot_reserve_page
    test rax,rax
    js .fail
    mov r15d,eax
    mov ebp,7
    cmp r15d,r12d
    je .fail
    mov rdi,[rel pool]
    mov esi,r15d
    mov rdx,[rel g3]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax],0x11
    jne .fail
    mov byte [rax],0x33
    mov rdi,[rel pool]
    mov esi,r15d
    mov rdx,[rel g3]
    mov ecx,1
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax],0x22
    jne .fail
    mov byte [rax],0x44
    mov ebp,8

    ; The source slot's original page must remain unchanged in both planes.
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel g0]
    xor ecx,ecx
    call sb_kv_pool_page
    cmp byte [rax],0x11
    jne .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel g0]
    mov ecx,1
    call sb_kv_pool_page
    cmp byte [rax],0x22
    jne .fail
    mov ebp,9

    ; Truncate clone to one page; release source then clone and reclaim all pages.
    mov rdi,[rel pool]
    mov esi,1
    mov edx,16
    call sb_kv_slot_truncate
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,1
    call sb_kv_slot_length
    cmp eax,16
    jne .fail
    mov ebp,10
    mov rdi,[rel pool]
    xor esi,esi
    call sb_kv_slot_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,1
    call sb_kv_slot_release
    test rax,rax
    jnz .fail
    mov rax,[rel pool]
    cmp dword [rax+kv_pool.free_count],4
    jne .fail
    mov ebp,11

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
