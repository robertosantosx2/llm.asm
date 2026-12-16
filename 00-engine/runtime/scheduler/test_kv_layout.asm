bits 64
default rel
%include "scheduler_abi.inc"
global _start

section .rodata
ok: db "PASS checked page-major KV layout geometry and offsets",10
ok_len equ $-ok

section .bss
alignb 8
layout: resb kv_layout_size

section .text
_start:
    ; Qwen3-0.6B: 28 layers, 8 KV heads, 128 FP32 elements, 16-token pages.
    lea rdi,[rel layout]
    mov esi,28
    mov edx,8
    mov ecx,128
    mov r8d,4
    call sb_kv_layout_init
    test rax,rax
    jnz .fail
    cmp qword [rel layout+kv_layout.page_bytes],1835008
    jne .fail
    cmp qword [rel layout+kv_layout.layer_bytes],229376
    jne .fail
    cmp qword [rel layout+kv_layout.head_bytes],8192
    jne .fail
    cmp qword [rel layout+kv_layout.token_bytes],512
    jne .fail

    ; page 2, layer 3, head 4, token 5, element 6 -> 4,393,496 bytes.
    lea rdi,[rel layout]
    mov esi,2
    mov edx,3
    mov ecx,4
    mov r8d,5
    mov r9d,6
    call sb_kv_layout_offset
    cmp rax,4393496
    jne .fail

    ; First element of first page is offset zero.
    lea rdi,[rel layout]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call sb_kv_layout_offset
    test rax,rax
    jnz .fail

    ; Reject each out-of-range coordinate class.
    lea rdi,[rel layout]
    xor esi,esi
    mov edx,28
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call sb_kv_layout_offset
    cmp rax,SB_INVALID
    jne .fail

    lea rdi,[rel layout]
    xor esi,esi
    xor edx,edx
    mov ecx,8
    xor r8d,r8d
    xor r9d,r9d
    call sb_kv_layout_offset
    cmp rax,SB_INVALID
    jne .fail

    lea rdi,[rel layout]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    mov r8d,16
    xor r9d,r9d
    call sb_kv_layout_offset
    cmp rax,SB_INVALID
    jne .fail

    lea rdi,[rel layout]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    mov r9d,128
    call sb_kv_layout_offset
    cmp rax,SB_INVALID
    jne .fail

    ; A physical-page multiplication that exceeds u64 must fail closed.
    lea rdi,[rel layout]
    mov rsi,-1
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call sb_kv_layout_offset
    cmp rax,SB_OVERFLOW
    jne .fail

    ; Reject zero geometry and detect overflow before publishing a layout.
    lea rdi,[rel layout]
    xor esi,esi
    mov edx,8
    mov ecx,128
    mov r8d,4
    call sb_kv_layout_init
    cmp rax,SB_INVALID
    jne .fail
    cmp qword [rel layout+kv_layout.page_bytes],1835008
    jne .fail

    ; Detect overflow in the head-dimension byte multiplication/16-token stride.
    lea rdi,[rel layout]
    mov esi,0xffffffff
    mov edx,0xffffffff
    mov ecx,0xffffffff
    mov r8d,0xffffffff
    call sb_kv_layout_init
    cmp rax,SB_OVERFLOW
    jne .fail
    cmp qword [rel layout+kv_layout.page_bytes],1835008
    jne .fail

    ; Also detect overflow in the layers * heads * page geometry product.
    lea rdi,[rel layout]
    mov esi,0xffffffff
    mov edx,0xffffffff
    mov ecx,1
    mov r8d,1
    call sb_kv_layout_init
    cmp rax,SB_OVERFLOW
    jne .fail
    cmp qword [rel layout+kv_layout.page_bytes],1835008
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
