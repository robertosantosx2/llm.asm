bits 64
default rel
%include "constants.inc"
%include "orchestra_commit_abi.inc"

global kv_backend_paged_ops
global kv_paged_bind_scheduler
global kv_paged_unbind_scheduler

extern dot_f32_avx2
extern softmax_avx2
extern saxpy_f32_avx2

section .text

; Paged backend transaction callbacks.
; user is the kv_pool*, while slot/version live in the transformer context.
kv_paged_begin:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov r15d,ecx
    mov r14d,[rbx+CTX_KV_SLOT]
    cmp r14d,NO_PARENT
    je .invalid_saved
    ; Refuse mismatched model/pool geometry before reserving any page.
    mov eax,[r12+kv_pool.layout+kv_layout.layers]
    cmp rax,[rbx+CTX_N_LAYERS]
    jne .invalid_saved
    mov eax,[r12+kv_pool.layout+kv_layout.heads]
    cmp rax,[rbx+CTX_N_KV_HEADS]
    jne .invalid_saved
    mov eax,[r12+kv_pool.layout+kv_layout.head_dim]
    cmp rax,[rbx+CTX_HEAD_DIM]
    jne .invalid_saved
    cmp dword [r12+kv_pool.layout+kv_layout.element_bytes],4
    jne .invalid_saved
    mov eax,[r12+kv_pool.max_tokens]
    cmp rax,[rbx+CTX_MAX_SEQ]
    jb .invalid_saved
    mov rdi,r12
    mov esi,r14d
    call sb_kv_slot_version
    cmp rax,[rbx+CTX_KV_VERSION]
    jne .invalid_saved
    ; Plan and prepare the matching one-token Orchestra work row first.
    mov rdi,[rel g_orchestra_scheduler]
    test rdi,rdi
    jz .invalid_saved
    lea rsi,[rel g_orchestra_work_row]
    mov edx,1
    mov ecx,1
    mov r8d,1
    call sb_plan
    cmp eax,1
    jne .invalid_saved
    cmp dword [rel g_orchestra_work_row+work.slot],r14d
    jne .invalid_saved
    cmp dword [rel g_orchestra_work_row+work.pos],r13d
    jne .invalid_saved
    cmp dword [rel g_orchestra_work_row+work.count],1
    jne .invalid_saved
    mov [rel g_orchestra_token],r15d
    mov rdi,[rel g_orchestra_scheduler]
    lea rsi,[rel g_orchestra_work_row]
    lea rdx,[rel g_orchestra_token]
    xor ecx,ecx
    call sb_prepare_complete
    test rax,rax
    js .return

    ; Only after scheduler reservation succeeds do we begin the KV transaction.
    mov rdi,r12
    mov esi,r14d
    mov edx,r13d
    call sb_kv_slot_begin
    test rax,rax
    js .abort_scheduler
    mov rdi,r12
    mov esi,r14d
    call sb_kv_slot_version
    mov [rbx+CTX_KV_VERSION],rax
    xor eax,eax
    jmp .return
.abort_scheduler:
    mov r15,rax
    mov rdi,[rel g_orchestra_scheduler]
    lea rsi,[rel g_orchestra_work_row]
    call sb_abort_complete
    mov rax,r15
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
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

kv_paged_store_layer:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov r14d,ecx
    mov ebp,[rbx+CTX_KV_SLOT]
    cmp ebp,NO_PARENT
    je .invalid_saved
    mov rdi,r12
    mov esi,ebp
    call sb_kv_slot_version
    cmp rax,[rbx+CTX_KV_VERSION]
    jne .invalid_saved
    mov rdi,r12
    mov esi,ebp
    mov edx,r14d
    mov ecx,r13d
    mov r8,[rbx+CTX_BUF_K]
    mov r9,[rbx+CTX_BUF_V]
    call sb_kv_slot_stage_layer
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; Resolve one historical page span. Arguments:
; pool, slot, layer, KV-head, plane, logical_len, logical_start, span_out.
kv_paged_span_history:
    test rdi,rdi
    jz .invalid
    test r11,r11
    jz .invalid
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
    mov r15,r11
    mov [rsp+kv_span_request.logical_len],r9d
    mov [rsp+kv_span_request.logical_start],r10d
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
.invalid:
    mov rax,SB_INVALID
    ret
.return:
    add rsp,kv_span_request_size + 4
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Page-wise causal attention. Historical spans use committed length=pos;
; the current token is resolved separately from the active transaction.
kv_paged_attention:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    test r8d,r8d
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,168
    mov rbx,rdi
    mov r12,rsi                    ; pool
    mov r13d,edx                   ; layer
    mov r14d,ecx                   ; position
    mov r15d,[rbx+CTX_KV_SLOT]      ; slot
    cmp r15d,NO_PARENT
    je .invalid_saved
    mov [rsp],r8d                  ; GQA ratio
    mov [rsp+4],r9d                ; attention scale bits
    mov [rsp+16],r14d
    mov [rsp+20],r13d
    mov [rsp+24],r15d
    mov eax,[rbx+CTX_HEAD_DIM]
    test eax,31                    ; AVX2 dot/SAXPY kernels require 32-float vectors
    jnz .invalid_saved
    mov eax,[rbx+CTX_N_HEADS]
    xor edx,edx
    div dword [rsp]                ; query heads must divide evenly by GQA ratio
    test edx,edx
    jnz .invalid_saved
    cmp rax,[rbx+CTX_N_KV_HEADS]
    jne .invalid_saved

    ; Fence every read against the version captured by the transformer context.
    mov rdi,r12
    mov esi,r15d
    call sb_kv_slot_version
    cmp rax,[rbx+CTX_KV_VERSION]
    jne .invalid_saved
    mov rax,[r12+kv_pool.layout+kv_layout.token_bytes]
    mov ecx,[rbx+CTX_HEAD_DIM]
    shl rcx,2
    cmp rax,rcx
    jne .invalid_saved
    mov [rsp+152],rax
    mov rax,[rbx+CTX_HEAD_DIM]
    shl rax,2
    mov [rsp+160],rax              ; bytes per query/output head

    mov dword [rsp+8],0            ; query head index
.head_loop:
    mov eax,[rsp+8]
    cmp rax,[rbx+CTX_N_HEADS]
    jae .success

    ; Grouped-query mapping: kv_head = query_head / GQA ratio.
    xor edx,edx
    div dword [rsp]
    mov [rsp+12],eax
    mov eax,[rsp+8]
    imul rax,[rsp+160]
    mov r10,[rbx+CTX_BUF_Q]
    add r10,rax
    mov [rsp+32],r10               ; query vector
    mov r10,[rbx+CTX_BUF_ATT_SCR]
    mov [rsp+40],r10               ; global score vector

    ; Scores for committed history [0, pos), page by page.
    mov dword [rsp+136],0          ; logical start
.history_k_span:
    mov eax,[rsp+136]
    cmp eax,[rsp+16]
    jae .current_k
    mov rdi,r12
    mov esi,r15d
    mov edx,r13d
    mov ecx,[rsp+12]
    mov r8d,PKV_K
    mov r9d,[rsp+16]               ; logical_len excludes current token
    mov r10d,[rsp+136]
    lea r11,[rsp+96]
    call kv_paged_span_history
    test rax,rax
    js .return
    mov rax,[r12+kv_pool.k_pool]
    add rax,[rsp+96+kv_span.byte_offset]
    mov [rsp+48],rax               ; K span base
    mov eax,[rsp+96+kv_span.token_count]
    mov [rsp+144],eax
    mov dword [rsp+140],0
.k_inner:
    mov eax,[rsp+140]
    cmp eax,[rsp+144]
    jae .k_next_span
    imul rax,[rsp+152]
    add rax,[rsp+48]
    mov rdi,[rsp+32]
    mov rsi,rax
    mov rdx,[rbx+CTX_HEAD_DIM]
    call dot_f32_avx2
    vmulss xmm0,xmm0,[rsp+4]
    mov eax,[rsp+136]
    add eax,[rsp+140]
    mov r10,[rsp+40]
    vmovss [r10+rax*4],xmm0
    inc dword [rsp+140]
    jmp .k_inner
.k_next_span:
    mov eax,[rsp+144]
    add [rsp+136],eax
    jmp .history_k_span

.current_k:
    mov rdi,r12
    mov esi,r15d
    mov edx,r13d
    mov ecx,[rsp+12]
    mov r8d,PKV_K
    lea r9,[rsp+96]
    call sb_kv_slot_tx_span
    test rax,rax
    js .return
    mov rax,[r12+kv_pool.k_pool]
    add rax,[rsp+96+kv_span.byte_offset]
    mov rdi,[rsp+32]
    mov rsi,rax
    mov rdx,[rbx+CTX_HEAD_DIM]
    call dot_f32_avx2
    vmulss xmm0,xmm0,[rsp+4]
    mov r10,[rsp+40]
    mov eax,[rsp+16]
    vmovss [r10+rax*4],xmm0

    ; One global softmax over all committed positions plus the staged token.
    mov rdi,[rsp+40]
    mov esi,[rsp+16]
    inc esi
    call softmax_avx2

    ; Zero the output head before the global V accumulation.
    mov eax,[rsp+8]
    imul rax,[rsp+160]
    mov r10,[rbx+CTX_BUF_ATT_OUT]
    add r10,rax
    mov [rsp+48],r10               ; output vector
    mov ecx,[rsp+160]
    shr ecx,2
    xor eax,eax
.zero_out:
    cmp eax,ecx
    jae .history_v_start
    mov dword [r10+rax*4],0
    inc eax
    jmp .zero_out

    ; Weighted V accumulation over committed history, page by page.
.history_v_start:
    mov dword [rsp+136],0
.history_v_span:
    mov eax,[rsp+136]
    cmp eax,[rsp+16]
    jae .current_v
    mov rdi,r12
    mov esi,r15d
    mov edx,r13d
    mov ecx,[rsp+12]
    mov r8d,PKV_V
    mov r9d,[rsp+16]
    mov r10d,[rsp+136]
    lea r11,[rsp+96]
    call kv_paged_span_history
    test rax,rax
    js .return
    mov rax,[r12+kv_pool.v_pool]
    add rax,[rsp+96+kv_span.byte_offset]
    mov [rsp+48],rax               ; V span base
    mov eax,[rsp+96+kv_span.token_count]
    mov [rsp+144],eax
    mov dword [rsp+140],0
.v_inner:
    mov eax,[rsp+140]
    cmp eax,[rsp+144]
    jae .v_next_span
    mov eax,[rsp+136]
    add eax,[rsp+140]
    mov r10,[rsp+40]
    vmovss xmm0,[r10+rax*4]
    mov eax,[rsp+140]
    imul rax,[rsp+152]
    add rax,[rsp+48]
    mov rdi,[rbx+CTX_BUF_ATT_OUT]
    mov ecx,[rsp+8]
    imul rcx,[rsp+160]
    add rdi,rcx
    mov rsi,rax
    mov rdx,[rbx+CTX_HEAD_DIM]
    call saxpy_f32_avx2
    inc dword [rsp+140]
    jmp .v_inner
.v_next_span:
    mov eax,[rsp+144]
    add [rsp+136],eax
    jmp .history_v_span

.current_v:
    mov rdi,r12
    mov esi,r15d
    mov edx,r13d
    mov ecx,[rsp+12]
    mov r8d,PKV_V
    lea r9,[rsp+96]
    call sb_kv_slot_tx_span
    test rax,rax
    js .return
    mov rax,[r12+kv_pool.v_pool]
    add rax,[rsp+96+kv_span.byte_offset]
    mov r10,[rsp+40]
    mov ecx,[rsp+16]
    vmovss xmm0,[r10+rcx*4]
    mov rdi,[rbx+CTX_BUF_ATT_OUT]
    mov eax,[rsp+8]
    imul rax,[rsp+160]
    add rdi,rax
    mov rdx,[rbx+CTX_HEAD_DIM]
    mov rsi,[r12+kv_pool.v_pool]
    add rsi,[rsp+96+kv_span.byte_offset]
    call saxpy_f32_avx2

    inc dword [rsp+8]
    jmp .head_loop

.success:
    xor eax,eax
.return:
    add rsp,168
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid_saved:
    mov rax,SB_INVALID
    jmp .return
.invalid:
    mov rax,SB_INVALID
    ret

kv_paged_commit:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov ebp,[rbx+CTX_KV_SLOT]
    cmp ebp,NO_PARENT
    je .invalid_saved
    cmp r13d,[rel g_orchestra_work_row+work.pos]
    jne .invalid_saved
    mov rdi,[rel g_orchestra_scheduler]
    test rdi,rdi
    jz .invalid_saved
    lea rsi,[rel g_orchestra_work_row]
    mov rdx,r12
    mov ecx,ebp
    mov r8,[rbx+CTX_KV_VERSION]
    call orchestra_joint_publish
    test rax,rax
    js .return
    mov rdi,r12
    mov esi,ebp
    call sb_kv_slot_version
    mov [rbx+CTX_KV_VERSION],rax
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

kv_paged_abort:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov ebp,[rbx+CTX_KV_SLOT]
    cmp ebp,NO_PARENT
    je .invalid_saved
    cmp r13d,[rel g_orchestra_work_row+work.pos]
    jne .invalid_saved
    mov rdi,[rel g_orchestra_scheduler]
    test rdi,rdi
    jz .invalid_saved
    lea rsi,[rel g_orchestra_work_row]
    mov rdx,r12
    mov ecx,ebp
    mov r8,[rbx+CTX_KV_VERSION]
    call orchestra_joint_abort
    test rax,rax
    js .return
    mov rdi,r12
    mov esi,ebp
    call sb_kv_slot_version
    mov [rbx+CTX_KV_VERSION],rax
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

section .bss
alignb 8
g_orchestra_scheduler: resq 1
g_orchestra_work_row: resb work_size
g_orchestra_token: resd 1

section .text
; Bind the scheduler arena used for one-token paged executor work rows.
kv_paged_bind_scheduler:
    test rdi,rdi
    jz .bind_invalid
    mov [rel g_orchestra_scheduler],rdi
    xor eax,eax
    ret
.bind_invalid:
    mov rax,SB_INVALID
    ret

kv_paged_unbind_scheduler:
    mov qword [rel g_orchestra_scheduler],0
    xor eax,eax
    ret

section .rodata
align 8
kv_backend_paged_ops:
    dq kv_paged_begin
    dq kv_paged_store_layer
    dq kv_paged_attention
    dq kv_paged_commit
    dq kv_paged_abort

section .note.GNU-stack noalloc noexec nowrite progbits
