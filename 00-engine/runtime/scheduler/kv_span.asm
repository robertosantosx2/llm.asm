bits 64
default rel
%include "scheduler_abi.inc"

section .text

; sb_kv_span(layout, request, out) -> 0 / SB_INVALID / SB_OVERFLOW.
; Resolves one bounded read-only span for a logical token position.
; The descriptor contains an offset relative to the selected K or V pool.
; No pool pointer is returned and no ownership/refcount is changed.
sb_kv_span:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    test rdx,rdx
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx

    mov r13d,[rbp+kv_span_request.logical_len]
    test r13d,r13d
    jz .invalid_saved
    mov r14d,[rbp+kv_span_request.logical_start]
    cmp r14d,r13d
    jae .invalid_saved
    mov eax,[rbp+kv_span_request.layer]
    cmp eax,[rbx+kv_layout.layers]
    jae .invalid_saved
    mov r8d,eax
    mov eax,[rbp+kv_span_request.head]
    cmp eax,[rbx+kv_layout.heads]
    jae .invalid_saved
    mov r9d,eax
    cmp dword [rbp+kv_span_request.plane],1
    ja .invalid_saved
    cmp dword [rbp+kv_span_request.physical_pages],0
    je .invalid_saved
    cmp qword [rbp+kv_span_request.page_map],0
    je .invalid_saved
    cmp qword [rbp+kv_span_request.page_generations],0
    je .invalid_saved
    cmp qword [rbx+kv_layout.page_bytes],0
    je .invalid_saved
    cmp qword [rbx+kv_layout.layer_bytes],0
    je .invalid_saved
    cmp qword [rbx+kv_layout.head_bytes],0
    je .invalid_saved
    cmp qword [rbx+kv_layout.token_bytes],0
    je .invalid_saved

    ; Resolve logical page -> physical allocator slot. IDs are not ordered.
    mov eax,r14d
    shr eax,4
    mov r10,[rbp+kv_span_request.page_map]
    mov r15d,[r10+rax*4]
    cmp r15d,NO_PARENT
    je .invalid_saved
    cmp r15d,[rbp+kv_span_request.physical_pages]
    jae .invalid_saved
    mov r10,[rbp+kv_span_request.page_generations]
    mov rax,[r10+r15*8]
    test rax,rax
    jz .invalid_saved
    mov [rsp+16],rax

    ; Number of valid tokens in this page, clipped at both boundaries.
    mov eax,r14d
    and eax,15
    mov ecx,16
    sub ecx,eax
    mov edx,r13d
    sub edx,r14d
    cmp edx,ecx
    cmovb ecx,edx
    mov [rsp+24],ecx

    ; page_base = physical_page * page_bytes
    mov eax,r15d
    mul qword [rbx+kv_layout.page_bytes]
    test rdx,rdx
    jnz .overflow_saved
    mov [rsp],rax

    ; intra = layer * layer_bytes + head * head_bytes
    mov eax,r8d
    mul qword [rbx+kv_layout.layer_bytes]
    test rdx,rdx
    jnz .overflow_saved
    mov r10,rax
    mov eax,r9d
    mul qword [rbx+kv_layout.head_bytes]
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    ; intra += token_in_page * token_bytes
    mov eax,r14d
    and eax,15
    mul qword [rbx+kv_layout.token_bytes]
    test rdx,rdx
    jnz .overflow_saved
    add r10,rax
    jc .overflow_saved

    ; byte_length = token_count * token_bytes
    mov eax,[rsp+24]
    mul qword [rbx+kv_layout.token_bytes]
    test rdx,rdx
    jnz .overflow_saved
    mov [rsp+8],rax

    ; A span must remain inside its physical page.
    mov rax,r10
    add rax,[rsp+8]
    jc .overflow_saved
    cmp rax,[rbx+kv_layout.page_bytes]
    ja .invalid_saved

    ; absolute pool-relative offset = page_base + intra
    mov rax,[rsp]
    add rax,r10
    jc .overflow_saved

    ; Publish the descriptor only after every check has succeeded.
    mov [r12+kv_span.logical_start],r14d
    mov ecx,[rsp+24]
    mov [r12+kv_span.token_count],ecx
    mov [r12+kv_span.physical_page],r15d
    mov ecx,[rbp+kv_span_request.plane]
    mov [r12+kv_span.plane],ecx
    mov rcx,[rsp+16]
    mov [r12+kv_span.generation],rcx
    mov [r12+kv_span.byte_offset],rax
    mov rcx,[rsp+8]
    mov [r12+kv_span.byte_length],rcx
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
    jmp .return
.overflow_saved:
    mov rax,SB_OVERFLOW
.return:
    add rsp,32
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
