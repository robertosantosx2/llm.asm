bits 64
default rel
%define ORCHESTRA_COMMIT_IMPLEMENTATION
%include "orchestra_commit_abi.inc"
section .text

; Caller is the single serial owner. Scheduler history was prepared before
; execution; every KV layer has been staged. No callback or allocation occurs
; between the two publishes.
orchestra_joint_publish:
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
    sub rsp,8
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13d,ecx
    mov eax,[rbp+work.slot]
    cmp eax,r13d
    jne .invalid_saved
    cmp dword [rbp+work.count],1
    jne .invalid_saved
    mov r14d,[rbp+work.pos]
    mov [rsp],r8
    mov rdi,r12
    mov esi,r13d
    call sb_kv_slot_version
    cmp rax,[rsp]
    jne .stale_kv
    mov rdi,r12
    mov esi,r13d
    call sb_kv_slot_length
    cmp eax,r14d
    jne .invalid_saved
    mov rdi,r12
    mov esi,r13d
    mov edx,r14d
    call sb_kv_slot_prepare_commit
    test rax,rax
    jnz .abort_both
    mov rdi,rbx
    mov rsi,rbp
    call sb_publish_complete
    test rax,rax
    jnz .abort_prepared
    ; After prepare, no legal KV mutator can invalidate this publication.
    mov rdi,r12
    mov esi,r13d
    mov edx,r14d
    call sb_kv_slot_publish_commit
    test rax,rax
    jnz .partial
    xor eax,eax
    jmp .out
.abort_both:
.abort_prepared:
    mov r15,rax
    mov rdi,r12
    mov esi,r13d
    mov edx,r14d
    call sb_kv_slot_abort
    test rax,rax
    jz .abort_scheduler
    mov r15,ORCH_ABORT_FAILED
.abort_scheduler:
    mov rdi,rbx
    mov rsi,rbp
    call sb_abort_complete
    test rax,rax
    jz .return_abort
    mov r15,ORCH_ABORT_FAILED
.return_abort:
    mov rax,r15
    jmp .out
.stale_kv:
    ; Do not abort a newer KV transaction that reused this numeric slot.
    mov rdi,rbx
    mov rsi,rbp
    call sb_abort_complete
    test rax,rax
    jz .stale_rejected
    mov rax,ORCH_ABORT_FAILED
    jmp .out
.stale_rejected:
    mov rax,ORCH_INVALID
    jmp .out
.partial:
    mov rax,ORCH_PARTIAL_COMMIT
    jmp .out
.invalid_saved:
    mov rax,ORCH_INVALID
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
    mov rax,ORCH_INVALID
    ret

; Attempt both aborts even if one cleanup reports an error.
orchestra_joint_abort:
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
    sub rsp,8
    mov r15,r8
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13d,ecx
    mov eax,[rbp+work.slot]
    cmp eax,r13d
    jne .invalid_saved
    mov r14d,[rbp+work.pos]
    mov rdi,r12
    mov esi,r13d
    call sb_kv_slot_version
    cmp rax,r15
    jne .stale_abort
    mov rdi,r12
    mov esi,r13d
    mov edx,r14d
    call sb_kv_slot_abort
    mov r14,rax
    mov rdi,rbx
    mov rsi,rbp
    call sb_abort_complete
    test r14,r14
    jnz .first_error
    test rax,rax
    jnz .second_error
    xor eax,eax
    jmp .out
.first_error:
    mov rax,r14
    jmp .out
.second_error:
    mov rax,ORCH_ABORT_FAILED
    jmp .out
.stale_abort:
    ; Retire only the scheduler reservation; never abort a different KV lifetime.
    mov rdi,rbx
    mov rsi,rbp
    call sb_abort_complete
    test rax,rax
    jz .stale_abort_rejected
    mov rax,ORCH_ABORT_FAILED
    jmp .out
.stale_abort_rejected:
    mov rax,ORCH_INVALID
    jmp .out
.invalid_saved:
    mov rax,ORCH_INVALID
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
    mov rax,ORCH_INVALID
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
