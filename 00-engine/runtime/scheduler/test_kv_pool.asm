bits 64
default rel
%include "kv_pool_abi.inc"
global _start

section .rodata
ok: db "PASS paired K/V page pool allocation, generations, references and COW",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size
pool:   resq 1
gen0:   resq 1
gen1:   resq 1
gen2:   resq 1
gen3:   resq 1

section .data
failmsg: db "::error::structured KV pool regression failed at stage "
fail_stage: db "00",10
fail_len equ $-failmsg

section .text
_start:
    mov r15d,1
    lea rdi,[rel layout]
    mov esi,2
    mov edx,2
    mov ecx,4
    mov r8d,4
    call sb_kv_layout_init
    test rax,rax
    jnz .fail
    lea rdi,[rel layout]
    mov esi,3
    call sb_kv_pool_create
    test rax,rax
    jz .fail
    mov [rel pool],rax
    mov r15d,2

    ; Allocate first page; generation begins at one.
    mov rdi,rax
    lea rsi,[rel gen0]
    call sb_kv_pool_alloc
    test rax,rax
    js .fail
    mov r12d,eax
    cmp qword [rel gen0],1
    jne .fail
    mov r15d,3

    ; Write distinct markers into both planes.
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    mov byte [rax],0x31
    mov byte [rax+1023],0x32
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    mov ecx,1
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    mov byte [rax],0x41
    mov byte [rax+1023],0x42
    mov r15d,4

    ; Share then COW. The new page must copy K and V and have a new identity.
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    call sb_kv_pool_retain
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    lea rcx,[rel gen1]
    call sb_kv_pool_cow
    test rax,rax
    js .fail
    mov r13d,eax
    cmp r13d,r12d
    je .fail
    cmp qword [rel gen1],1
    jne .fail
    mov r15d,5
    mov rdi,[rel pool]
    mov esi,r13d
    mov rdx,[rel gen1]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax],0x31
    jne .fail
    cmp byte [rax+1023],0x32
    jne .fail
    mov rdi,[rel pool]
    mov esi,r13d
    mov rdx,[rel gen1]
    mov ecx,1
    call sb_kv_pool_page
    test rax,rax
    jz .fail
    cmp byte [rax],0x41
    jne .fail
    cmp byte [rax+1023],0x42
    jne .fail
    mov r15d,6

    ; Mutating the COW page must not alter the shared original.
    mov byte [rax],0x55
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    mov ecx,1
    call sb_kv_pool_page
    cmp byte [rax],0x41
    jne .fail
    mov r15d,7

    ; Drop both original owners; stale generation and double release reject.
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    call sb_kv_pool_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    call sb_kv_pool_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    mov ecx,0
    call sb_kv_pool_page
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    call sb_kv_pool_release
    cmp rax,SB_INVALID
    jne .fail
    mov r15d,8

    ; Reallocation may reuse the ID, but must advance its lifetime generation.
    mov rdi,[rel pool]
    lea rsi,[rel gen2]
    call sb_kv_pool_alloc
    test rax,rax
    js .fail
    cmp eax,r12d
    jne .fail
    cmp qword [rel gen2],2
    jne .fail
    mov r15d,9

    ; Exhaustion is explicit; releasing every live page restores capacity.
    mov rdi,[rel pool]
    lea rsi,[rel gen3]
    call sb_kv_pool_alloc
    test rax,rax
    js .fail
    mov r14d,eax
    mov rdi,[rel pool]
    lea rsi,[rel gen3]
    call sb_kv_pool_alloc
    cmp rax,SB_FULL
    jne .fail
    mov r15d,10

    mov rdi,[rel pool]
    mov esi,r13d
    mov rdx,[rel gen1]
    call sb_kv_pool_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen2]
    call sb_kv_pool_release
    test rax,rax
    jnz .fail
    mov rdi,[rel pool]
    mov esi,r14d
    mov rdx,[rel gen3]
    call sb_kv_pool_release
    test rax,rax
    jnz .fail

    mov rdi,[rel pool]
    mov esi,r12d
    mov rdx,[rel gen0]
    call sb_kv_pool_retain
    cmp rax,SB_INVALID
    jne .fail
    mov r15d,11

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
    mov eax,r15d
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
