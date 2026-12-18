; sb_admit(arena, slot, prompt_length, decode_steps). A restored prefix may
; already occupy this slot. Budgets are absolute after admission.
sb_admit:
    cmp esi,[rdi+arena.slots]
    jae invalid
    ABI_CALL row_addr
    cmp dword [rax+seq.active],0
    jne invalid
    cmp dword [rax+seq.pending_active],0
    jne invalid
    cmp edx,[rax+seq.len]
    jb invalid
    add ecx,edx
    jc invalid
    cmp ecx,[rdi+arena.limit]
    ja invalid
    mov [rax+seq.prompt],edx
    mov [rax+seq.end],ecx
    cmp ecx,[rax+seq.len]
    setne byte [rax+seq.active]
    inc qword [rax+seq.version]
    xor eax,eax
    ret

; sb_plan(arena, out_work, row_capacity, token_budget, prefill_chunk)
; -> number of rows. Each visited slot appears at most once. Advance the
; scan cursor past the last emitted slot so a large prefill cannot starve
; other slots when budget is smaller than the active set.
sb_plan:
    test r8d,r8d
    jz invalid
    test edx,edx
    jz .empty
    test ecx,ecx
    jz .empty
    test rsi,rsi
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    mov rbx,rsi
    mov ebp,edx
    mov r12d,ecx
    mov r13d,[rdi+arena.slots]
    mov r9d,[rdi+arena.cursor]
    xor r11d,r11d
.scan:
    mov esi,r9d
    inc r9d
    cmp r9d,[rdi+arena.slots]
    jb .position
    xor r9d,r9d
.position:
    ABI_CALL row_addr
    cmp dword [rax+seq.active],0
    je .next
    cmp dword [rax+seq.pending_active],0
    jne .next
    mov ecx,[rax+seq.len]
    cmp ecx,[rax+seq.end]
    jae .next
    mov edx,[rax+seq.prompt]
    sub edx,ecx
    jbe .decode
    cmp edx,r8d
    cmova edx,r8d
    cmp edx,r12d
    cmova edx,r12d
    mov dword [rbx+work.kind],SB_PREFILL
    jmp .emit
.decode:
    mov edx,1
    mov dword [rbx+work.kind],SB_DECODE
.emit:
    mov [rbx+work.slot],esi
    mov [rbx+work.pos],ecx
    mov [rbx+work.count],edx
    mov rax,[rax+seq.version]
    mov [rbx+work.version],rax
    mov [rdi+arena.cursor],r9d
    add rbx,work_size
    inc r11d
    sub r12d,edx
    jz .done
    cmp r11d,ebp
    je .done
.next:
    dec r13d
    jnz .scan
.done:
    mov eax,r11d
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.empty:
    xor eax,eax
    ret


; sb_prepare_complete(arena, work*, token_ids, kv_or_null).
; Reserves one token without advancing seq.len or seq.version. Only one-token
; rows are accepted. Shared partial tails are copied to an unmapped reserved
; page; private partial tails are written beyond the committed length.
sb_prepare_complete:
    test rsi,rsi
    jz invalid
    test rdx,rdx
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov r14,rcx
    mov esi,[r12+work.slot]
    cmp esi,[rbx+arena.slots]
    jae .bad
    ABI_CALL row_addr
    mov rbp,rax
    cmp dword [rbp+seq.active],0
    je .bad
    cmp dword [rbp+seq.pending_active],0
    jne .bad
    mov rax,[r12+work.version]
    cmp [rbp+seq.version],rax
    jne .bad
    mov r15d,[rbp+seq.len]
    cmp [r12+work.pos],r15d
    jne .bad
    cmp dword [r12+work.count],1
    jne .bad
    cmp r15d,[rbp+seq.prompt]
    jae .decode
    cmp dword [r12+work.kind],SB_PREFILL
    jne .bad
    lea eax,[r15+1]
    cmp eax,[rbp+seq.prompt]
    ja .bad
    jmp .reserve
.decode:
    cmp dword [r12+work.kind],SB_DECODE
    jne .bad
    cmp r15d,[rbp+seq.end]
    jae .bad
.reserve:
    mov esi,[r12+work.slot]
    ABI_CALL table_addr
    mov [rsp],rax
    mov eax,r15d
    shr eax,4
    mov ecx,eax
    mov r10,[rsp]
    mov eax,[r10+rcx*4]
    mov [rsp+8],eax
    mov dword [rsp+12],0
    test r15d,15
    jz .allocate
    cmp eax,NO_PARENT
    je .bad
    cmp eax,[rbx+arena.blocks]
    jae .bad
    mov r10,[rbx+arena.refs]
    cmp dword [r10+rax*4],0
    je .bad
    cmp dword [r10+rax*4],1
    je .use_existing
.allocate:
    cmp dword [rbx+arena.nfree],0
    jne .take_page
    mov rdi,rbx
    xor esi,esi
    ABI_CALL evict_leaf
    test eax,eax
    jnz .allocate
    mov rax,SB_FULL
    jmp .out
.take_page:
    mov rdi,rbx
    ABI_CALL take
    mov [rsp+16],eax
    mov dword [rsp+12],1
    test r15d,15
    jz .store_token
    ; Copy the committed prefix of a shared partial page into the reservation.
    mov eax,[rsp+8]
    shl eax,4
    mov r10,[rbx+arena.tokens]
    lea rsi,[r10+rax*4]
    mov eax,[rsp+16]
    shl eax,4
    lea rdi,[r10+rax*4]
    mov ecx,r15d
    and ecx,15
    rep movsd
    mov eax,[rbx+arena.stride]
    mov ecx,r15d
    and ecx,15
    imul rcx,rax
    mov edx,[rsp+8]
    shl edx,4
    imul rdx,rax
    mov r10,[rbx+arena.kv]
    lea rsi,[r10+rdx]
    mov edx,[rsp+16]
    shl edx,4
    imul rdx,rax
    lea rdi,[r10+rdx]
    rep movsb
    jmp .store_token
.use_existing:
    mov [rsp+16],eax
.store_token:
    mov eax,[rsp+16]
    shl eax,4
    mov edx,r15d
    and edx,15
    add eax,edx
    mov r10,[rbx+arena.tokens]
    mov edx,[r13]
    mov [r10+rax*4],edx
    mov eax,[rbx+arena.stride]
    mov edx,[rsp+16]
    shl edx,4
    imul rdx,rax
    mov ecx,r15d
    and ecx,15
    imul rcx,rax
    add rdx,rcx
    mov r10,[rbx+arena.kv]
    lea rdi,[r10+rdx]
    test r14,r14
    jz .zero_kv
    mov rsi,r14
    mov rcx,rax
    rep movsb
    jmp .record
.zero_kv:
    mov rcx,rax
    xor eax,eax
    rep stosb
.record:
    mov eax,[rsp+16]
    mov [rbp+seq.pending_page],eax
    mov eax,[rsp+12]
    mov [rbp+seq.pending_flags],eax
    mov [rbp+seq.pending_pos],r15d
    mov rax,[r12+work.version]
    mov [rbp+seq.pending_version],rax
    mov dword [rbp+seq.pending_active],1
    xor eax,eax
    jmp .out
.bad:
    mov rax,SB_INVALID
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Publish a prepared token. Slot mutation is fenced until publish/abort/release.
; No allocation or fallible work remains after successful prepare.
sb_publish_complete:
    test rsi,rsi
    jz invalid
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov esi,[r12+work.slot]
    cmp esi,[rbx+arena.slots]
    jae .bad
    ABI_CALL row_addr
    mov rbp,rax
    cmp dword [rbp+seq.active],0
    je .bad
    cmp dword [rbp+seq.pending_active],1
    jne .bad
    mov rax,[r12+work.version]
    cmp [rbp+seq.version],rax
    jne .bad
    cmp [rbp+seq.pending_version],rax
    jne .bad
    mov r13d,[r12+work.pos]
    cmp r13d,[rbp+seq.pending_pos]
    jne .bad
    cmp r13d,[rbp+seq.len]
    jne .bad
    cmp dword [r12+work.count],1
    jne .bad
    cmp r13d,[rbp+seq.prompt]
    jae .decode_kind
    cmp dword [r12+work.kind],SB_PREFILL
    jne .bad
    jmp .map_check
.decode_kind:
    cmp dword [r12+work.kind],SB_DECODE
    jne .bad
.map_check:
    mov esi,[r12+work.slot]
    ABI_CALL table_addr
    mov [rsp],rax
    mov ecx,r13d
    shr ecx,4
    mov r10d,[rax+rcx*4]
    mov edx,[rbp+seq.pending_flags]
    test edx,1
    jz .existing_page
    mov eax,[rbp+seq.pending_page]
    cmp eax,[rbx+arena.blocks]
    jae .bad
    mov r11,[rbx+arena.refs]
    cmp dword [r11+rax*4],1
    jne .bad
    test r13d,15
    jz .install
    cmp r10d,NO_PARENT
    je .bad
    cmp r10d,[rbx+arena.blocks]
    jae .bad
    mov r11,[rbx+arena.refs]
    cmp dword [r11+r10*4],0
    je .bad
.install:
    mov rax,[rsp]
    mov edx,[rbp+seq.pending_page]
    mov [rax+rcx*4],edx
    test r13d,15
    jz .finish
    mov eax,r10d
    ABI_CALL drop
    jmp .finish
.existing_page:
    cmp r10d,[rbp+seq.pending_page]
    jne .bad
.finish:
    lea eax,[r13+1]
    mov [rbp+seq.len],eax
    inc qword [rbp+seq.version]
    cmp eax,[rbp+seq.end]
    jb .clear
    mov dword [rbp+seq.active],0
.clear:
    mov dword [rbp+seq.pending_active],0
    mov dword [rbp+seq.pending_flags],0
    mov dword [rbp+seq.pending_page],NO_PARENT
    xor eax,eax
    jmp .out
.bad:
    mov rax,SB_INVALID
.out:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Abort a prepared token. Bytes written beyond seq.len remain invisible.
sb_abort_complete:
    test rsi,rsi
    jz invalid
    push rbx
    push rbp
    push r12
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov esi,[r12+work.slot]
    cmp esi,[rbx+arena.slots]
    jae .bad
    ABI_CALL row_addr
    mov rbp,rax
    cmp dword [rbp+seq.pending_active],1
    jne .bad
    mov rax,[r12+work.version]
    cmp [rbp+seq.pending_version],rax
    jne .bad
    mov eax,[r12+work.pos]
    cmp eax,[rbp+seq.pending_pos]
    jne .bad
    cmp dword [rbp+seq.pending_flags],0
    je .clear
    mov eax,[rbp+seq.pending_page]
    mov rdi,rbx
    ABI_CALL drop
.clear:
    mov dword [rbp+seq.pending_active],0
    mov dword [rbp+seq.pending_flags],0
    mov dword [rbp+seq.pending_page],NO_PARENT
    xor eax,eax
    jmp .out
.bad:
    mov rax,SB_INVALID
.out:
    add rsp,8
    pop r12
    pop rbp
    pop rbx
    ret


; sb_complete(arena, work*, token_ids, kv_or_null) -> 0 or a negative error.
; A failed reservation leaves work retryable. A stale completion changes nothing.
sb_complete:
    test rsi,rsi
    jz invalid
    mov r11,rsi
    mov esi,[r11+work.slot]
    cmp esi,[rdi+arena.slots]
    jae invalid
    ABI_CALL row_addr
    cmp dword [rax+seq.active],0
    je invalid
    cmp dword [rax+seq.pending_active],0
    jne invalid
    mov r9,[r11+work.version]
    cmp [rax+seq.version],r9
    jne invalid
    mov r9d,[rax+seq.len]
    cmp [r11+work.pos],r9d
    jne invalid
    mov r8d,[r11+work.count]
    test r8d,r8d
    jz invalid
    cmp r9d,[rax+seq.prompt]
    jae .decode
    cmp dword [r11+work.kind],SB_PREFILL
    jne invalid
    add r9d,r8d
    jc invalid
    cmp r9d,[rax+seq.prompt]
    ja invalid
    jmp .append
.decode:
    cmp dword [r11+work.kind],SB_DECODE
    jne invalid
    cmp r8d,1
    jne invalid
    cmp r9d,[rax+seq.end]
    jae invalid
.append:
    push rax
    ABI_CALL sb_extend
    pop rdx
    test rax,rax
    jnz .done
    mov ecx,[rdx+seq.len]
    cmp ecx,[rdx+seq.end]
    jb .done
    mov dword [rdx+seq.active],0
.done:
    ret

; sb_release(arena, slot) cancels/finishes a request and releases all KV.
; sb_finish(arena, slot) -> 0 or a negative error.
; Deactivate a completed request without truncating token history or freeing
; its pages. This permits the next chat turn to extend the same slot via admit.
sb_finish:
    cmp esi,[rdi+arena.slots]
    jae invalid
    ABI_CALL row_addr
    cmp dword [rax+seq.pending_active],0
    jne invalid
    cmp dword [rax+seq.active],0
    je .finished
    mov dword [rax+seq.active],0
    inc qword [rax+seq.version]
.finished:
    xor eax,eax
    ret

sb_release:
    cmp esi,[rdi+arena.slots]
    jae invalid
    ABI_CALL row_addr
    mov r11,rax
    cmp dword [r11+seq.pending_active],0
    je .release_slot
    cmp dword [r11+seq.pending_flags],0
    je .clear_pending
    mov eax,[r11+seq.pending_page]
    ABI_CALL drop
.clear_pending:
    mov dword [r11+seq.pending_active],0
    mov dword [r11+seq.pending_flags],0
    mov dword [r11+seq.pending_page],NO_PARENT
.release_slot:
    mov dword [r11+seq.active],0
    inc qword [r11+seq.version]
    xor edx,edx
    jmp sb_truncate
