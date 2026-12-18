bits 64
default rel
%define KV_TX_IMPLEMENTATION
%include "kv_tx_abi.inc"

section .text

; Begin one token at the exact committed tail. The page is made exclusive before
; any layer can write. The committed length remains unchanged until commit.
sb_kv_slot_begin:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.max_tokens]
    jae .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+r12*4],0
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    cmp [r10+r12*4],r13d
    jne .invalid_saved

    mov eax,r13d
    shr eax,4
    mov rdi,rbx
    mov esi,r12d
    mov edx,eax
    mov rcx,rsp
    call sb_kv_slot_reserve_page
    test rax,rax
    js .out

    ; Clear this slot's per-layer staged bitmap.
    mov ecx,[rbx+kv_pool.layout+kv_layout.layers]
    mov eax,r12d
    imul rax,rcx
    mov r10,[rbx+kv_pool.slot_tx_layers]
    lea rdi,[r10+rax*4]
    xor eax,eax
    rep stosd
    mov r10,[rbx+kv_pool.slot_tx_pos]
    mov [r10+r12*4],r13d
    mov r10,[rbx+kv_pool.slot_tx_active]
    mov dword [r10+r12*4],1
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+r12*8]
    xor eax,eax
    jmp .out
.invalid_saved:
    mov rax,SB_INVALID
.out:
    add rsp,8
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

; Stage one complete layer's K and V vectors. Source format is
; [kv_head][head_dim], one head vector after another, for this token.
sb_kv_slot_stage_layer:
    test rdi,rdi
    jz .invalid
    test r8,r8
    jz .invalid
    test r9,r9
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp ecx,[rdi+kv_pool.layout+kv_layout.layers]
    jae .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,72
    mov rbx,rdi
    mov ebp,esi
    mov r12d,edx
    mov r13d,ecx
    mov r14,r8
    mov r15,r9

    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+rbp*4],1
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_tx_pos]
    cmp [r10+rbp*4],r12d
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    cmp [r10+rbp*4],r12d
    jne .invalid_saved

    ; Reject duplicate layer writes before touching either plane.
    mov eax,[rbx+kv_pool.layout+kv_layout.layers]
    imul rax,rbp
    add rax,r13
    mov r10,[rbx+kv_pool.slot_tx_layers]
    cmp dword [r10+rax*4],0
    jne .invalid_saved

    ; Resolve the physical page and its current lifetime generation.
    mov eax,ebp
    imul rax,[rbx+kv_pool.pitch]
    mov ecx,r12d
    shr ecx,4
    add rax,rcx
    mov r10,[rbx+kv_pool.slot_maps]
    mov r11d,[r10+rax*4]
    cmp r11d,NO_PARENT
    je .invalid_saved
    cmp r11d,[rbx+kv_pool.blocks]
    jae .invalid_saved
    mov [rsp+16],r11d
    mov r10,[rbx+kv_pool.generations]
    mov rax,[r10+r11*8]
    test rax,rax
    jz .invalid_saved
    mov [rsp+24],rax

    ; Obtain synchronous K and V page borrows.
    mov rdi,rbx
    mov esi,r11d
    mov rdx,[rsp+24]
    xor ecx,ecx
    call sb_kv_pool_page
    test rax,rax
    jz .invalid_saved
    mov [rsp],rax
    mov rdi,rbx
    mov esi,[rsp+16]
    mov rdx,[rsp+24]
    mov ecx,PKV_V
    call sb_kv_pool_page
    test rax,rax
    jz .invalid_saved
    mov [rsp+8],rax

    ; byte offset within the physical page:
    ; layer * layer_bytes + token_in_page * token_bytes.
    mov eax,r13d
    mul qword [rbx+kv_pool.layout+kv_layout.layer_bytes]
    test rdx,rdx
    jnz .invalid_saved
    mov [rsp+32],rax
    mov eax,r12d
    and eax,15
    mul qword [rbx+kv_pool.layout+kv_layout.token_bytes]
    test rdx,rdx
    jnz .invalid_saved
    add [rsp+32],rax
    jc .invalid_saved
    mov rax,[rbx+kv_pool.layout+kv_layout.token_bytes]
    mov [rsp+40],rax
    mov rax,[rbx+kv_pool.layout+kv_layout.head_bytes]
    mov [rsp+48],rax
    mov eax,[rbx+kv_pool.layout+kv_layout.heads]
    mov [rsp+56],eax

    ; Scatter one vector per KV head into the page-major layer/head planes.
    xor r11d,r11d
.head_loop:
    cmp r11d,[rsp+56]
    jae .mark_staged
    mov rdi,[rsp]
    mov rax,r11
    imul rax,[rsp+48]
    add rdi,[rsp+32]
    add rdi,rax
    mov rsi,r14
    mov rax,r11
    imul rax,[rsp+40]
    add rsi,rax
    mov rcx,[rsp+40]
    rep movsb

    mov rdi,[rsp+8]
    mov rax,r11
    imul rax,[rsp+48]
    add rdi,[rsp+32]
    add rdi,rax
    mov rsi,r15
    mov rax,r11
    imul rax,[rsp+40]
    add rsi,rax
    mov rcx,[rsp+40]
    rep movsb
    inc r11d
    jmp .head_loop

.mark_staged:
    mov eax,[rbx+kv_pool.layout+kv_layout.layers]
    imul rax,rbp
    add rax,r13
    mov r10,[rbx+kv_pool.slot_tx_layers]
    mov dword [r10+rax*4],1
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,72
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

; Resolve the currently staged token for one layer/head. The span is bounded
; to [position, position+1), and is available only after that layer was staged.
sb_kv_slot_tx_span:
    test rdi,rdi
    jz .invalid
    test r9,r9
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.layout+kv_layout.layers]
    jae .invalid
    cmp ecx,[rdi+kv_pool.layout+kv_layout.heads]
    jae .invalid
    cmp r8d,PKV_V
    ja .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,kv_span_request_size + 4 ; pad request to keep SysV call sites 16-byte aligned
    mov rbx,rdi
    mov ebp,esi
    mov r12d,edx
    mov r13d,ecx
    mov r14d,r8d
    mov r15,r9

    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+rbp*4],1
    jne .invalid_saved
    mov eax,[rbx+kv_pool.layout+kv_layout.layers]
    imul rax,rbp
    add rax,r12
    mov r10,[rbx+kv_pool.slot_tx_layers]
    cmp dword [r10+rax*4],1
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_tx_pos]
    mov eax,[r10+rbp*4]
    mov [rsp+kv_span_request.logical_start],eax
    inc eax
    mov [rsp+kv_span_request.logical_len],eax
    mov [rsp+kv_span_request.layer],r12d
    mov [rsp+kv_span_request.head],r13d
    mov [rsp+kv_span_request.plane],r14d
    mov eax,[rbx+kv_pool.blocks]
    mov [rsp+kv_span_request.physical_pages],eax
    mov r10,[rbx+kv_pool.slot_maps]
    mov eax,ebp
    imul rax,[rbx+kv_pool.pitch]
    lea r10,[r10+rax*4]
    mov [rsp+kv_span_request.page_map],r10
    mov r10,[rbx+kv_pool.generations]
    mov [rsp+kv_span_request.page_generations],r10

    lea rdi,[rbx+kv_pool.layout]
    mov rsi,rsp
    mov rdx,r15
    call sb_kv_span
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,kv_span_request_size + 4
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


; Prepare validates every staged layer and freezes the transaction (state 2).
; No committed length/version is changed and no allocation occurs.
sb_kv_slot_prepare_commit:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.max_tokens]
    jae .invalid
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+r12*4],1
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_tx_pos]
    cmp [r10+r12*4],r13d
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    cmp [r10+r12*4],r13d
    jne .invalid_saved
    mov r14d,[rbx+kv_pool.layout+kv_layout.layers]
    mov eax,r12d
    imul rax,r14
    mov r10,[rbx+kv_pool.slot_tx_layers]
    lea r10,[r10+rax*4]
    xor ecx,ecx
.check_layers:
    cmp ecx,r14d
    jae .prepared
    cmp dword [r10+rcx*4],1
    jne .invalid_saved
    inc ecx
    jmp .check_layers
.prepared:
    mov r10,[rbx+kv_pool.slot_tx_active]
    mov dword [r10+r12*4],2
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; Publish a prepared token. After prepare, the slot is fenced against begin,
; stage, truncate, clone and release. Publication performs no allocation.
sb_kv_slot_publish_commit:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.max_tokens]
    jae .invalid
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+r12*4],2
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_tx_pos]
    cmp [r10+r12*4],r13d
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    cmp [r10+r12*4],r13d
    jne .invalid_saved
    mov r14d,[rbx+kv_pool.layout+kv_layout.layers]
    mov eax,r12d
    imul rax,r14
    mov r10,[rbx+kv_pool.slot_tx_layers]
    lea r10,[r10+rax*4]
    xor ecx,ecx
.check_layers:
    cmp ecx,r14d
    jae .publish
    cmp dword [r10+rcx*4],1
    jne .invalid_saved
    inc ecx
    jmp .check_layers
.publish:
    lea eax,[r13+1]
    mov r10,[rbx+kv_pool.slot_lengths]
    mov [r10+r12*4],eax
    mov r10,[rbx+kv_pool.slot_tx_active]
    mov dword [r10+r12*4],0
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+r12*8]
    mov rdi,[rbx+kv_pool.slot_tx_layers]
    mov eax,r12d
    imul rax,r14
    lea rdi,[rdi+rax*4]
    mov ecx,r14d
    xor eax,eax
    rep stosd
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; Compatibility wrapper preserves the original one-call commit ABI.
sb_kv_slot_commit:
    push rbx
    push rbp
    push r12
    mov rbx,rdi
    mov ebp,esi
    mov r12d,edx
    call sb_kv_slot_prepare_commit
    test rax,rax
    jnz .done
    mov rdi,rbx
    mov esi,ebp
    mov edx,r12d
    call sb_kv_slot_publish_commit
.done:
    pop r12
    pop rbp
    pop rbx
    ret

; Abort hides all staged bytes by leaving committed length unchanged. The page
; reservation remains owned by the slot and can be reused by a later retry.
sb_kv_slot_abort:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov r10,[rbx+kv_pool.slot_tx_active]
    mov eax,[r10+r12*4]
    cmp eax,1
    je .abort_active
    cmp eax,2
    jne .invalid_saved
.abort_active:
    mov r10,[rbx+kv_pool.slot_tx_pos]
    cmp [r10+r12*4],r13d
    jne .invalid_saved
    mov r14d,[rbx+kv_pool.layout+kv_layout.layers]
    mov r10,[rbx+kv_pool.slot_tx_layers]
    mov eax,r12d
    imul rax,r14
    lea rdi,[r10+rax*4]
    mov ecx,r14d
    xor eax,eax
    rep stosd
    mov r10,[rbx+kv_pool.slot_tx_active]
    mov dword [r10+r12*4],0
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+r12*8]
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
