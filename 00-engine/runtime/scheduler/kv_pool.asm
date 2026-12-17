bits 64
default rel
%define KV_POOL_IMPLEMENTATION
%include "kv_pool_abi.inc"

section .text

; sb_kv_pool_create(layout*, physical_pages) -> pool* or NULL.
; The K and V pools have identical geometry but independent mappings.
sb_kv_pool_create:
    test rdi,rdi
    jz .bad
    test esi,esi
    jz .bad
    cmp esi,1<<20
    ja .bad
    cmp qword [rdi+kv_layout.page_bytes],0
    je .bad
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbp,rdi
    mov r13d,esi

    ; All region sizes are checked before the first mapping is published.
    mov eax,r13d
    shl rax,2
    mov r12,rax                    ; refs_bytes
    mov rax,r13
    shl rax,3
    mov r14,rax                    ; generation_bytes
    mov rax,[rbp+kv_layout.page_bytes]
    mul r13
    test rdx,rdx
    jnz .bad_saved
    test rax,rax
    jz .bad_saved
    mov rbx,rax                    ; data_bytes

    xor edi,edi
    mov esi,kv_pool_size
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .bad_saved
    mov r15,rax
    mov qword [r15+kv_pool.mapping_bytes],kv_pool_size
    mov [r15+kv_pool.blocks],r13d
    mov [r15+kv_pool.free_count],r13d
    mov rax,[rbp+kv_layout.page_bytes]
    mov [r15+kv_pool.page_bytes],rax
    mov [r15+kv_pool.refs_bytes],r12
    mov [r15+kv_pool.generation_bytes],r14
    mov [r15+kv_pool.stack_bytes],r12
    mov [r15+kv_pool.data_bytes],rbx
    lea rdi,[r15+kv_pool.layout]
    mov rsi,rbp
    mov ecx,kv_layout_size/8
    rep movsq

    ; Reference counts.
    xor edi,edi
    mov rsi,r12
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .cleanup_object
    mov [r15+kv_pool.refs],rax

    ; Lifetime generations.
    xor edi,edi
    mov rsi,r14
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .cleanup_refs
    mov [r15+kv_pool.generations],rax

    ; Free stack.
    xor edi,edi
    mov rsi,r12
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .cleanup_generations
    mov [r15+kv_pool.free_stack],rax
    xor ecx,ecx
.init_stack:
    cmp ecx,r13d
    jae .map_k
    mov r10,[r15+kv_pool.free_stack]
    mov [r10+rcx*4],ecx
    inc ecx
    jmp .init_stack

.map_k:
    xor edi,edi
    mov rsi,rbx
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .cleanup_stack
    mov [r15+kv_pool.k_pool],rax

.map_v:
    xor edi,edi
    mov rsi,rbx
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .cleanup_k
    mov [r15+kv_pool.v_pool],rax
    mov rax,r15
    jmp .return

.cleanup_k:
    mov rdi,[r15+kv_pool.k_pool]
    mov rsi,rbx
    mov eax,11
    syscall
.cleanup_stack:
    mov rdi,[r15+kv_pool.free_stack]
    mov rsi,r12
    mov eax,11
    syscall
.cleanup_generations:
    mov rdi,[r15+kv_pool.generations]
    mov rsi,r14
    mov eax,11
    syscall
.cleanup_refs:
    mov rdi,[r15+kv_pool.refs]
    mov rsi,r12
    mov eax,11
    syscall
.cleanup_object:
    mov rdi,r15
    mov esi,kv_pool_size
    mov eax,11
    syscall
.bad_saved:
    xor eax,eax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.bad:
    xor eax,eax
    ret

sb_kv_pool_destroy:
    test rdi,rdi
    jz .bad
    push rbx
    mov rbx,rdi
    mov rdi,[rbx+kv_pool.slot_mapping]
    test rdi,rdi
    jz .no_slots
    mov rsi,[rbx+kv_pool.slot_mapping_bytes]
    mov eax,11
    syscall
.no_slots:
    mov rdi,[rbx+kv_pool.k_pool]
    mov rsi,[rbx+kv_pool.data_bytes]
    mov eax,11
    syscall
    mov rdi,[rbx+kv_pool.v_pool]
    mov rsi,[rbx+kv_pool.data_bytes]
    mov eax,11
    syscall
    mov rdi,[rbx+kv_pool.free_stack]
    mov rsi,[rbx+kv_pool.stack_bytes]
    mov eax,11
    syscall
    mov rdi,[rbx+kv_pool.generations]
    mov rsi,[rbx+kv_pool.generation_bytes]
    mov eax,11
    syscall
    mov rdi,[rbx+kv_pool.refs]
    mov rsi,[rbx+kv_pool.refs_bytes]
    mov eax,11
    syscall
    mov rdi,rbx
    mov rsi,[rbx+kv_pool.mapping_bytes]
    mov eax,11
    syscall
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rax,SB_INVALID
    ret

; sb_kv_pool_alloc(pool, generation_out) -> page ID or SB_FULL.
; Generation zero is reserved. A counter that would wrap permanently retires
; that physical page instead of allowing an ABA lifetime collision.
sb_kv_pool_alloc:
    test rdi,rdi
    jz .invalid
    test rsi,rsi
    jz .invalid
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
.loop:
    mov ecx,[rbx+kv_pool.free_count]
    test ecx,ecx
    jz .full
    dec ecx
    mov [rbx+kv_pool.free_count],ecx
    mov r10,[rbx+kv_pool.free_stack]
    mov eax,[r10+rcx*4]
    mov r11,[rbx+kv_pool.generations]
    mov rdx,[r11+rax*8]
    cmp rdx,-1
    je .loop                       ; retired on generation exhaustion
    inc rdx
    test rdx,rdx
    jz .loop
    mov [r11+rax*8],rdx
    mov [r12],rdx
    mov r10,[rbx+kv_pool.refs]
    mov dword [r10+rax*4],1
    jmp .done
.full:
    mov rax,SB_FULL
    jmp .out
.done:
    ; EAX still contains the physical page ID.
.out:
    pop r12
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; sb_kv_pool_retain(pool, page, generation) -> status.
sb_kv_pool_retain:
    test rdi,rdi
    jz .invalid
    mov esi,esi
    cmp esi,[rdi+kv_pool.blocks]
    jae .invalid
    mov r10,[rdi+kv_pool.generations]
    cmp [r10+rsi*8],rdx
    jne .invalid
    test rdx,rdx
    jz .invalid
    mov r10,[rdi+kv_pool.refs]
    cmp dword [r10+rsi*4],0
    je .invalid
    cmp dword [r10+rsi*4],0xffffffff
    je .full
    inc dword [r10+rsi*4]
    xor eax,eax
    ret
.full:
    mov rax,SB_FULL
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; sb_kv_pool_release(pool, page, generation) -> status.
sb_kv_pool_release:
    test rdi,rdi
    jz .invalid
    mov esi,esi
    cmp esi,[rdi+kv_pool.blocks]
    jae .invalid
    test rdx,rdx
    jz .invalid
    mov r10,[rdi+kv_pool.generations]
    cmp [r10+rsi*8],rdx
    jne .invalid
    mov r10,[rdi+kv_pool.refs]
    cmp dword [r10+rsi*4],0
    je .invalid
    cmp dword [r10+rsi*4],1
    jne .drop
    mov ecx,[rdi+kv_pool.free_count]
    cmp ecx,[rdi+kv_pool.blocks]
    jae .invalid
.drop:
    dec dword [r10+rsi*4]
    jnz .ok
    mov r11,[rdi+kv_pool.free_stack]
    mov [r11+rcx*4],esi
    inc dword [rdi+kv_pool.free_count]
.ok:
    xor eax,eax
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; sb_kv_pool_cow(pool, old_page, old_generation, new_generation_out).
; Returns a distinct page containing byte-identical K and V payloads. The
; caller swaps its logical map first, then releases the old page reference.
sb_kv_pool_cow:
    test rdi,rdi
    jz .invalid
    test rcx,rcx
    jz .invalid
    mov esi,esi
    cmp esi,[rdi+kv_pool.blocks]
    jae .invalid
    test rdx,rdx
    jz .invalid
    mov r10,[rdi+kv_pool.generations]
    cmp [r10+rsi*8],rdx
    jne .invalid
    mov r10,[rdi+kv_pool.refs]
    cmp dword [r10+rsi*4],0
    je .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov ebp,esi
    mov r13,rcx
    mov rdi,rbx
    mov rsi,r13
    call sb_kv_pool_alloc
    test rax,rax
    js .out
    mov r14d,eax                  ; new page ID
    mov r10,[rbx+kv_pool.generations]
    mov rax,[r10+r14*8]
    mov [r13],rax
    ; Copy the complete K page.
    mov r10,[rbx+kv_pool.k_pool]
    mov rdi,r14
    imul rdi,[rbx+kv_pool.page_bytes]
    add rdi,r10
    mov rsi,rbp
    imul rsi,[rbx+kv_pool.page_bytes]
    add rsi,r10
    mov rcx,[rbx+kv_pool.page_bytes]
    rep movsb
    ; Copy the complete V page.
    mov r10,[rbx+kv_pool.v_pool]
    mov rdi,r14
    imul rdi,[rbx+kv_pool.page_bytes]
    add rdi,r10
    mov rsi,rbp
    imul rsi,[rbx+kv_pool.page_bytes]
    add rsi,r10
    mov rcx,[rbx+kv_pool.page_bytes]
    rep movsb
    mov eax,r14d
.out:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; Borrow a page base for synchronous internal access. The caller must not
; retain the pointer across any allocator mutation. plane is PKV_K or PKV_V.
sb_kv_pool_page:
    test rdi,rdi
    jz .bad
    mov esi,esi
    cmp esi,[rdi+kv_pool.blocks]
    jae .bad
    test rdx,rdx
    jz .bad
    cmp ecx,PKV_V
    ja .bad
    mov r10,[rdi+kv_pool.generations]
    cmp [r10+rsi*8],rdx
    jne .bad
    mov r10,[rdi+kv_pool.refs]
    cmp dword [r10+rsi*4],0
    je .bad
    mov rax,[rdi+kv_pool.page_bytes]
    imul rax,rsi
    jc .bad
    test ecx,ecx
    jnz .v
    add rax,[rdi+kv_pool.k_pool]
    ret
.v:
    add rax,[rdi+kv_pool.v_pool]
    ret
.bad:
    xor eax,eax
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
