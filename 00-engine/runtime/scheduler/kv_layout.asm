bits 64
default rel
%include "scheduler_abi.inc"

section .text

; sb_kv_layout_init(layout, layers, kv_heads, head_dim, element_bytes)
; Builds checked strides for [physical_page][layer][kv_head]
; [token_in_page][head_dim]. K and V are separate page pools.
; Returns 0, SB_INVALID, or SB_FULL on arithmetic overflow.
sb_kv_layout_init:
    test rdi,rdi
    jz .invalid
    test esi,esi
    jz .invalid
    test edx,edx
    jz .invalid
    test ecx,ecx
    jz .invalid
    test r8d,r8d
    jz .invalid
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r10d,esi
    mov r11d,edx
    mov r12d,ecx
    mov r13d,r8d

    ; head_dim_bytes = head_dim * element_bytes
    mov eax,r12d
    mov r8d,r13d
    mul r8
    test rdx,rdx
    jnz .overflow
    mov r9,rax

    ; token_bytes = 16 * head_dim_bytes (check all four high bits).
    mov rdx,rax
    shr rdx,60
    test rdx,rdx
    jnz .overflow
    shl rax,4
    jc .overflow
    mov rsi,rax

    ; head_bytes = 16 * head_dim * element_bytes
    ; layer_bytes = kv_heads * head_bytes
    mov rax,rsi
    mul r11
    test rdx,rdx
    jnz .overflow
    mov rcx,rax

    ; page_bytes = layers * layer_bytes
    mul r10
    test rdx,rdx
    jnz .overflow

    mov [rbx+kv_layout.layers],r10d
    mov [rbx+kv_layout.heads],r11d
    mov [rbx+kv_layout.head_dim],r12d
    mov [rbx+kv_layout.element_bytes],r13d
    mov [rbx+kv_layout.page_bytes],rax
    mov [rbx+kv_layout.layer_bytes],rcx
    mov [rbx+kv_layout.head_bytes],rsi
    mov [rbx+kv_layout.token_bytes],r9
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret
.overflow:
    pop r13
    pop r12
    pop rbx
    mov rax,SB_OVERFLOW
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; sb_kv_layout_offset(layout, physical_page, layer, kv_head,
;                     token_in_page, head_dim_index) -> byte offset
; The returned offset is relative to the selected K or V pool base.
; Returns SB_INVALID for an out-of-range coordinate and SB_FULL on overflow.
sb_kv_layout_offset:
    test rdi,rdi
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13,rcx
    mov r14,r8
    mov r15,r9

    cmp r12d,[rbx+kv_layout.layers]
    jae .invalid_saved
    cmp r13d,[rbx+kv_layout.heads]
    jae .invalid_saved
    cmp r14d,16
    jae .invalid_saved
    cmp r15d,[rbx+kv_layout.head_dim]
    jae .invalid_saved

    ; physical_page * page_bytes
    mov rax,rbp
    mul qword [rbx+kv_layout.page_bytes]
    test rdx,rdx
    jnz .overflow_saved
    mov r10,rax

    ; layer * layer_bytes
    mov rax,r12
    mul qword [rbx+kv_layout.layer_bytes]
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    ; kv_head * head_bytes
    mov rax,r13
    mul qword [rbx+kv_layout.head_bytes]
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    ; token_in_page * token_bytes
    mov rax,r14
    mul qword [rbx+kv_layout.token_bytes]
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    ; head_dim_index * element_bytes
    mov eax,r15d
    mov ecx,[rbx+kv_layout.element_bytes]
    mul rcx
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    mov rax,r10
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
    jmp .return
.overflow_saved:
    mov rax,SB_OVERFLOW
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
