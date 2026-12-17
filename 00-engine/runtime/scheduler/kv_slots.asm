bits 64
default rel
%define KV_SLOTS_IMPLEMENTATION
%include "kv_slots_abi.inc"

section .text

; sb_kv_pool_slots_init(pool, slots, max_tokens).
; One metadata mapping contains the slot->logical-page maps, lengths and versions.
sb_kv_pool_slots_init:
    test rdi,rdi
    jz .invalid
    test esi,esi
    jz .invalid
    test edx,edx
    jz .invalid
    cmp esi,65536
    ja .invalid
    cmp edx,1<<20
    ja .invalid
    cmp dword [rdi+kv_pool.slot_count],0
    jne .invalid
    cmp dword [rdi+kv_pool.layout+kv_layout.layers],0
    je .invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov rbx,rdi
    mov r13d,esi
    mov r14d,edx
    mov eax,edx
    add eax,15
    jc .invalid_saved
    shr eax,4
    mov r12d,eax                  ; logical pages per slot
    mov rax,r13
    mul r12
    test rdx,rdx
    jnz .invalid_saved
    cmp rax,1<<24                ; cap page-map entries to 64 MiB
    ja .invalid_saved
    shl rax,2
    mov r15,rax                  ; map bytes
    mov [rsp],rax

    ; lengths offset = map_bytes; versions offset = align8(map + slots*4).
    mov rax,r15
    mov rdx,r13
    shl rdx,2
    add rax,rdx
    jc .invalid_saved
    add rax,7
    jc .invalid_saved
    and rax,-8
    mov [rsp+8],rax              ; versions offset

    ; tx_active follows versions; tx_pos and layer bitmap are aligned regions.
    mov rdx,r13
    shl rdx,3
    add rax,rdx
    jc .invalid_saved
    add rax,7
    jc .invalid_saved
    and rax,-8
    mov [rsp+16],rax             ; tx_active offset
    mov rdx,r13
    shl rdx,2
    add rax,rdx
    jc .invalid_saved
    add rax,7
    jc .invalid_saved
    and rax,-8
    mov [rsp+24],rax             ; tx_pos offset
    mov rdx,r13
    shl rdx,2
    add rax,rdx
    jc .invalid_saved
    add rax,7
    jc .invalid_saved
    and rax,-8
    mov [rsp+32],rax             ; tx_layers offset

    mov eax,[rbx+kv_pool.layout+kv_layout.layers]
    mov ecx,eax
    mov rax,r13
    mul rcx
    test rdx,rdx
    jnz .invalid_saved
    cmp rax,1<<24                ; cap layer bitmap entries
    ja .invalid_saved
    shl rax,2
    add rax,[rsp+32]
    jc .invalid_saved
    mov [rsp+40],rax             ; total mapping bytes

    xor edi,edi
    mov rsi,rax
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .full_saved
    mov rbp,rax
    mov [rbx+kv_pool.slot_mapping],rax
    mov rax,[rsp+40]
    mov [rbx+kv_pool.slot_mapping_bytes],rax
    mov [rbx+kv_pool.slot_maps],rbp
    mov rax,[rsp]
    lea rax,[rbp+rax]
    mov [rbx+kv_pool.slot_lengths],rax
    mov rax,[rsp+8]
    lea rax,[rbp+rax]
    mov [rbx+kv_pool.slot_versions],rax
    mov rax,[rsp+16]
    lea rax,[rbp+rax]
    mov [rbx+kv_pool.slot_tx_active],rax
    mov rax,[rsp+24]
    lea rax,[rbp+rax]
    mov [rbx+kv_pool.slot_tx_pos],rax
    mov rax,[rsp+32]
    lea rax,[rbp+rax]
    mov [rbx+kv_pool.slot_tx_layers],rax
    mov [rbx+kv_pool.slot_count],r13d
    mov [rbx+kv_pool.max_tokens],r14d
    mov [rbx+kv_pool.pitch],r12d

    ; Anonymous mappings are zeroed. Mark every logical page as unmapped.
    mov rdi,rbp
    mov rax,r13
    imul rax,r12
    mov rcx,rax
    mov eax,NO_PARENT
    rep stosd
    xor eax,eax
    jmp .return
.full_saved:
    mov rax,SB_FULL
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,48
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

; sb_kv_slot_reserve_page(pool, slot, logical_page, generation_out).
; Returns an exclusive writable page. Shared pages are COW-copied in both planes.
sb_kv_slot_reserve_page:
    test rdi,rdi
    jz .invalid
    test rcx,rcx
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.pitch]
    jae .invalid
    mov r10,[rdi+kv_pool.slot_tx_active]
    cmp dword [r10+rsi*4],0
    jne .invalid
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
    mov r14,rcx
    mov eax,esi
    imul rax,[rbx+kv_pool.pitch]
    add rax,r13
    mov r10,[rbx+kv_pool.slot_maps]
    lea rbp,[r10+rax*4]           ; map entry, preserved across calls
    mov eax,[rbp]
    cmp eax,NO_PARENT
    jne .existing

    ; Allocate and publish a fresh page mapping.
    mov rdi,rbx
    mov rsi,r14
    call sb_kv_pool_alloc
    test rax,rax
    js .out
    mov [rbp],eax
    jmp .out

.existing:
    mov r15d,eax                  ; old physical page
    cmp eax,[rbx+kv_pool.blocks]
    jae .invalid_saved
    mov r10,[rbx+kv_pool.generations]
    mov rdx,[r10+r15*8]
    test rdx,rdx
    jz .invalid_saved
    mov r10,[rbx+kv_pool.refs]
    mov ecx,[r10+r15*4]
    test ecx,ecx
    jz .invalid_saved
    mov [r14],rdx
    cmp ecx,1
    je .return_old

    ; Allocate/copy both K and V before swapping the slot's map entry.
    mov [rsp],rdx
    mov rdi,rbx
    mov esi,r15d
    mov rcx,r14
    call sb_kv_pool_cow
    test rax,rax
    js .out
    mov r12d,eax                  ; new page ID
    mov [rbp],eax
    mov rdi,rbx
    mov esi,r15d
    mov rdx,[rsp]
    call sb_kv_pool_release
    test rax,rax
    jnz .invalid_saved
    mov r10,[rbx+kv_pool.generations]
    mov rax,[r10+r12*8]
    mov [r14],rax
    mov eax,r12d
    jmp .out
.return_old:
    mov eax,r15d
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

; sb_kv_slot_commit_length(pool, slot, new_length).
; Caller must finish all layer/head K and V writes before this visibility fence.
sb_kv_slot_commit_length:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.max_tokens]
    ja .invalid
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12d,esi
    mov r13d,edx
    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+r12*4],0
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    mov eax,[r10+r12*4]
    cmp r13d,eax
    jb .invalid_saved
    cmp r13d,eax
    je .ok
    mov eax,r13d
    add eax,15
    shr eax,4
    mov r10,[rbx+kv_pool.slot_maps]
    mov ecx,[rbx+kv_pool.pitch]
    imul rdx,r12,1
    imul rdx,rcx
    lea r11,[r10+rdx*4]
    xor edx,edx
.check:
    cmp edx,eax
    jae .publish
    mov r8d,[r11+rdx*4]
    cmp r8d,NO_PARENT
    je .invalid_saved
    cmp r8d,[rbx+kv_pool.blocks]
    jae .invalid_saved
    mov r9,[rbx+kv_pool.refs]
    cmp dword [r9+r8*4],0
    je .invalid_saved
    mov r9,[rbx+kv_pool.generations]
    cmp qword [r9+r8*8],0
    je .invalid_saved
    inc edx
    jmp .check
.publish:
    mov r10,[rbx+kv_pool.slot_lengths]
    mov [r10+r12*4],r13d
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+r12*8]
.ok:
    xor eax,eax
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    pop r13
    pop r12
    pop rbx
    ret
.invalid:
    mov rax,SB_INVALID
    ret

; sb_kv_slot_truncate(pool, slot, new_length).
; Releases every mapped logical page beyond ceil(new_length/16), including
; pages reserved speculatively beyond the committed tail.
sb_kv_slot_truncate:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.max_tokens]
    ja .invalid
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
    mov qword [rsp],0
    mov r10,[rbx+kv_pool.slot_lengths]
    mov ebp,[r10+r12*4]
    cmp r13d,ebp
    ja .invalid_saved
    mov eax,r13d
    add eax,15
    shr eax,4
    mov r14d,eax                  ; first page to release
    mov r15,[rbx+kv_pool.slot_maps]
    mov eax,r12d
    imul rax,[rbx+kv_pool.pitch]
    lea r15,[r15+rax*4]
.loop:
    cmp r14d,[rbx+kv_pool.pitch]
    jae .publish
    mov eax,[r15+r14*4]
    cmp eax,NO_PARENT
    je .next
    cmp eax,[rbx+kv_pool.blocks]
    jae .invalid_saved
    mov r10,[rbx+kv_pool.generations]
    mov rdx,[r10+rax*8]
    test rdx,rdx
    jz .invalid_saved
    mov rdi,rbx
    mov esi,eax
    call sb_kv_pool_release
    test rax,rax
    jnz .invalid_saved
    mov dword [r15+r14*4],NO_PARENT
    mov qword [rsp],1
.next:
    inc r14d
    jmp .loop
.publish:
    cmp r13d,ebp
    jne .changed
    cmp qword [rsp],0
    je .ok
.changed:
    mov r10,[rbx+kv_pool.slot_lengths]
    mov [r10+r12*4],r13d
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+r12*8]
.ok:
    xor eax,eax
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

; Release all page mappings and reset one slot.
sb_kv_slot_release:
    xor edx,edx
    jmp sb_kv_slot_truncate

; sb_kv_slot_clone(pool, dst, src, length).
; Retain the complete source prefix first; only then replace destination mappings.
sb_kv_slot_clone:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp edx,[rdi+kv_pool.slot_count]
    jae .invalid
    cmp ecx,[rdi+kv_pool.max_tokens]
    ja .invalid
    cmp esi,edx
    jne .different
    mov edx,ecx
    jmp sb_kv_slot_truncate
.different:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov rbx,rdi
    mov ebp,esi                   ; destination
    mov r12d,edx                  ; source
    mov r13d,ecx                  ; prefix length
    mov r10,[rbx+kv_pool.slot_tx_active]
    cmp dword [r10+rbp*4],0
    jne .invalid_saved
    cmp dword [r10+r12*4],0
    jne .invalid_saved
    mov r10,[rbx+kv_pool.slot_lengths]
    cmp r13d,[r10+r12*4]
    ja .invalid_saved
    mov eax,r13d
    add eax,15
    shr eax,4
    mov [rsp+16],eax              ; page count
    mov dword [rsp+20],0          ; retained count
    mov r10,[rbx+kv_pool.slot_maps]
    mov eax,r12d
    imul rax,[rbx+kv_pool.pitch]
    lea r10,[r10+rax*4]
    mov [rsp],r10                 ; source map
    mov r10,[rbx+kv_pool.slot_maps]
    mov eax,ebp
    imul rax,[rbx+kv_pool.pitch]
    lea r10,[r10+rax*4]
    mov [rsp+8],r10               ; destination map

    ; Validate the entire source prefix before taking any new references.
    xor r14d,r14d
.validate:
    cmp r14d,[rsp+16]
    jae .retain_start
    mov r10,[rsp]
    mov eax,[r10+r14*4]
    cmp eax,NO_PARENT
    je .invalid_saved
    cmp eax,[rbx+kv_pool.blocks]
    jae .invalid_saved
    mov r11,[rbx+kv_pool.refs]
    cmp dword [r11+rax*4],0
    je .invalid_saved
    mov r11,[rbx+kv_pool.generations]
    cmp qword [r11+rax*8],0
    je .invalid_saved
    inc r14d
    jmp .validate

.retain_start:
    xor r14d,r14d
.retain_loop:
    cmp r14d,[rsp+16]
    jae .replace_destination
    mov r10,[rsp]
    mov esi,[r10+r14*4]
    mov r11,[rbx+kv_pool.generations]
    mov rdx,[r11+rsi*8]
    mov rdi,rbx
    call sb_kv_pool_retain
    test rax,rax
    jnz .rollback
    inc dword [rsp+20]
    inc r14d
    jmp .retain_loop

.replace_destination:
    mov rdi,rbx
    mov esi,ebp
    call sb_kv_slot_release
    test rax,rax
    jnz .rollback
    xor r14d,r14d
.copy_map:
    cmp r14d,[rsp+16]
    jae .publish
    mov r10,[rsp]
    mov eax,[r10+r14*4]
    mov r11,[rsp+8]
    mov [r11+r14*4],eax
    inc r14d
    jmp .copy_map
.publish:
    mov r10,[rbx+kv_pool.slot_lengths]
    mov [r10+rbp*4],r13d
    mov r10,[rbx+kv_pool.slot_versions]
    inc qword [r10+rbp*8]
    xor eax,eax
    jmp .return

.rollback:
    mov r14d,0
.rollback_loop:
    cmp r14d,[rsp+20]
    jae .failed
    mov r10,[rsp]
    mov esi,[r10+r14*4]
    mov r11,[rbx+kv_pool.generations]
    mov rdx,[r11+rsi*8]
    mov rdi,rbx
    call sb_kv_pool_release
    inc r14d
    jmp .rollback_loop
.failed:
    mov rax,SB_FULL
    jmp .return
.invalid_saved:
    mov rax,SB_INVALID
.return:
    add rsp,24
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

sb_kv_slot_length:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    mov r10,[rdi+kv_pool.slot_lengths]
    mov eax,[r10+rsi*4]
    ret
.invalid:
    mov rax,SB_INVALID
    ret

sb_kv_slot_version:
    test rdi,rdi
    jz .invalid
    cmp esi,[rdi+kv_pool.slot_count]
    jae .invalid
    mov r10,[rdi+kv_pool.slot_versions]
    mov rax,[r10+rsi*8]
    ret
.invalid:
    mov rax,SB_INVALID
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
