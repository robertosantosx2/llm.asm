bits 64
default rel
%include "scheduler_abi.inc"
global _start

section .rodata
ok: db "PASS bounded page-major KV spans across fragmented physical pages",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size
page_map: resd 3
alignb 8
generations: resq 10
request: resb kv_span_request_size
span: resb kv_span_size
old_span: resb kv_span_size

section .text
_start:
    lea rdi,[rel layout]
    mov esi,28
    mov edx,8
    mov ecx,128
    mov r8d,4
    call sb_kv_layout_init
    test rax,rax
    jnz .fail

    ; Logical pages map to deliberately fragmented physical slots 7, 2, 9.
    mov dword [rel page_map],7
    mov dword [rel page_map+4],2
    mov dword [rel page_map+8],9
    mov qword [rel generations+7*8],41
    mov qword [rel generations+2*8],12
    mov qword [rel generations+9*8],77

    ; Request starts at token 15: the span must stop at this page boundary.
    mov dword [rel request+kv_span_request.logical_len],35
    mov dword [rel request+kv_span_request.logical_start],15
    mov dword [rel request+kv_span_request.layer],3
    mov dword [rel request+kv_span_request.head],4
    mov dword [rel request+kv_span_request.plane],0
    mov dword [rel request+kv_span_request.physical_pages],10
    lea rax,[rel page_map]
    mov [rel request+kv_span_request.page_map],rax
    lea rax,[rel generations]
    mov [rel request+kv_span_request.page_generations],rax
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    test rax,rax
    jnz .fail
    cmp dword [rel span+kv_span.logical_start],15
    jne .fail
    cmp dword [rel span+kv_span.token_count],1
    jne .fail
    cmp dword [rel span+kv_span.physical_page],7
    jne .fail
    cmp qword [rel span+kv_span.generation],41
    jne .fail
    cmp dword [rel span+kv_span.plane],0
    jne .fail
    ; 7*page_bytes + 3*layer_bytes + 4*head_bytes + 15*token_bytes
    mov rax,7
    imul rax,1835008
    add rax,3*65536+4*8192+15*512
    cmp [rel span+kv_span.byte_offset],rax
    jne .fail
    cmp qword [rel span+kv_span.byte_length],512
    jne .fail

    ; Start of second logical page resolves to physical page 2 and 16 tokens.
    mov dword [rel request+kv_span_request.logical_start],16
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    test rax,rax
    jnz .fail
    cmp dword [rel span+kv_span.token_count],16
    jne .fail
    cmp dword [rel span+kv_span.physical_page],2
    jne .fail
    cmp qword [rel span+kv_span.generation],12
    jne .fail
    cmp qword [rel span+kv_span.byte_length],8192
    jne .fail

    ; Final partial logical page reports only its three valid tokens.
    mov dword [rel request+kv_span_request.logical_start],32
    mov dword [rel request+kv_span_request.plane],1
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    test rax,rax
    jnz .fail
    cmp dword [rel span+kv_span.token_count],3
    jne .fail
    cmp dword [rel span+kv_span.physical_page],9
    jne .fail
    cmp dword [rel span+kv_span.plane],1
    jne .fail
    cmp qword [rel span+kv_span.byte_length],1536
    jne .fail

    ; Invalid coordinates and missing/recycled physical pages fail closed.
    lea rdi,[rel span]
    mov ecx,kv_span_size/8
    xor eax,eax
    rep stosq
    mov dword [rel request+kv_span_request.logical_start],35
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail
    cmp qword [rel span+kv_span.generation],0
    jne .fail

    mov dword [rel request+kv_span_request.logical_start],16
    mov dword [rel request+kv_span_request.layer],28
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail
    mov dword [rel request+kv_span_request.layer],3
    mov dword [rel request+kv_span_request.head],8
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail
    mov dword [rel request+kv_span_request.head],4
    mov dword [rel request+kv_span_request.plane],2
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail
    mov dword [rel request+kv_span_request.plane],0
    mov dword [rel page_map+4],10
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail
    mov dword [rel page_map+4],2
    mov qword [rel generations+2*8],0
    lea rdi,[rel layout]
    lea rsi,[rel request]
    lea rdx,[rel span]
    call sb_kv_span
    cmp rax,SB_INVALID
    jne .fail

    mov eax,1
    mov edi,1
    lea rsi,[rel ok]
    mov edx,ok_len
    syscall
    xor edi,edi
    jmp .exit
.fail:
    mov edi,1
.exit:
    mov eax,60
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
