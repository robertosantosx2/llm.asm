# Qwen4-35B-A3B: lessons from Strata and a controlled follow-up experiment

**Status:** research note / experiment plan; no runtime implementation is proposed by this document.  
**Scope:** extract storage, residency, profiling, and validation contracts that can inform the pure-NASM work in phases 01–03.  
**External reference runtime:** [alesha-pro/Strata](https://github.com/alesha-pro/Strata), pinned at `ead3842d1a8f8020e54ddaa24da26d77bce071ca` for the follow-up experiment.  
**Original MSI baseline:** [LEONES PR #311](https://github.com/robertosantosx2/LEONES/pull/311), archived report for the 2026-12-08 run.

## 1. Executive summary

The useful result is not that a 35B MoE model became a small NASM model. It is that the Strata experiment made the *residency problem* observable: model tensors remain in their original files, a bounded subset of expert data is cached in GPU memory, a larger complementary working set is held in pinned host RAM, and additional expert reads are served on demand through file I/O and the operating-system page cache.

This suggests a portable design contract for a future NASM host-side loader:

1. identify each expert independently of its physical location;
2. separate the immutable file index from the mutable residency map;
3. account for GPU, pinned-RAM, pageable-RAM, and file-backed tiers separately;
4. make promotion, eviction, and fallback explicit state transitions;
5. expose counters that prove where bytes came from and how much latency each tier added.

This is a **design transfer**, not a proposal to port Strata, CUDA, C++, its runtime, or its kernels into `llm.asm`.

## 2. Evidence from the MSI run (do not overstate it)

The archived experiment used Qwen4-35B-A3B GSQ-RCO IQ3_XXS (3.25 bpw), Strata commit `6328e2f1e9a0a959a34080ea510818c6107efbd3`, an Intel i7-12650H, 16 GiB RAM, RTX 3050 Laptop 4 GiB (sm_86), driver 580.196.07, and CUDA Toolkit 13.4.92.

The best observed run was a **single measurement**, not a median:

- prompt: 49 tokens;
- context: 512;
- generation cap: 320 tokens;
- prefill: 15.47 tok/s;
- decode: 6.34 tok/s;
- TTFT: 7.97 s;
- four pool workers, CPU affinity 4–7;
- command used `--prefill 128 --spec 2`.

The two shorter runs at context 256 measured 16.3 / 5.46 tok/s (96 output tokens) and 15.4 / 5.98 tok/s (192 output tokens). These runs are not directly interchangeable with the 320-token run. All three are single observations.

### 2.1 What the memory report actually measured

The report records phase-specific counters; do not sum them as though they described one simultaneous snapshot:

- expert profile: 40 × 256 = 10,240 ranked expert slots;
- GPU expert cache: 528 slots in the second and third runs;
- complementary pinned host cache: about 3.88–3.89 GiB in run 2 and 4.26 GiB in run 3;
- run 2 decode: 3,274.3 MB read from files;
- run 3 decode: 2,655 MB of `pread` over 6,281 calls;
- run 3 prefill: 3,127 experts streamed, 1,285 via DMA, 213 resident, and 86 sent to CPU;
- run 3 file-cache preflight estimated that the cache could retain 42% of the read working set;
- fetch wait during decode: 52.2 ms per round in the reported summary.

These figures show why “mapped”, “cached”, “resident”, and “read from SSD” must not be used as synonyms. A file-backed page may be in the OS page cache; a pinned host buffer is a different allocation; a GPU slot is another residency tier. The report does not establish that every `pread` byte was a physical SSD read.

### 2.2 Artifact identity and packing

The experiment used:

- source shard `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 bytes, SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`;
- trunk40, 15,051,128,128 bytes, SHA-256 `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`;
- profile `expert-profile-40x256.bin`, 81,944 bytes, SHA-256 `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36`;
- external IQ4_NL PLE/engram file, 11,520,258,240 bytes, SHA-256 `419b93856e79a6f23381698d3b6b75042c57786af92c3010405b7b808dc4b4`.

The Strata pack report lists 901 indexed tensors, 231 served natively, 321 conversions (80 exact and 241 rounded), a 1.74 GiB arena, and 0.63 GiB of compat-BF16 data. **Do not describe `dense.bin` or the dense arena as the expert store.** Keep dense tensors, routed experts, PLE, and metadata as separate inventory classes.

### 2.3 Correctness limitations that remain open

- The main answer was semantically correct, but generation continued after `<|im_end|>`; clean turn termination remains pending.
- Speculative decoding accepted 0/8 drafts in the longest run. The observed decode rate must not be attributed to speculative acceleration.
- The PLE was used during inference, but the independent PLE parity tool did not validate the split GGUF as a single file.
- The published rates are individual observations, not stable benchmark statistics.

Source of record: [LEONES Qwen4 MSI report, PR #311](https://github.com/robertosantosx2/LEONES/pull/311).

## 3. What is reusable in pure-NASM llm.asm

The repository contribution contract requires phases 01–03 to remain 100% x86-64 NASM: no C/C++, Rust, CUDA, libc, libm, or new runtime dependencies. The following are therefore **contracts and future design requirements**, not a port of Strata internals.

### 3.1 Stable expert identity

An expert must have a stable logical key independent of where its bytes currently reside:

`(model_id, layer_id, expert_id, tensor_role, quant_format)`

The immutable model index should describe file identity, byte offset, byte length, alignment, quantization type, and checksum. The mutable residency map should describe the current tier and slot. Never rewrite a GGUF offset to mean “GPU slot”.

### 3.2 Explicit residency tiers

A future host-side loader may model these tiers:

| Tier | Meaning | Required accounting |
|---|---|---|
| GPU cache | Device-resident expert slots | slots, bytes, hit/miss, transfer bytes, eviction |
| Pinned host cache | Locked host buffers ready for DMA | bytes pinned, pin failures, promotion/demotion |
| Pageable host cache | Reusable host pages not guaranteed to stay resident | RSS, reclaim, refaults |
| File-backed source | Immutable GGUF/pack bytes | logical reads, major/minor faults, read latency |

A bare-metal phase has no Linux page cache or CUDA tier. Its implementation must expose only tiers it actually supports; do not pretend that file-backed paging exists in the bare-metal image.

### 3.3 State machine and invariants

Minimum states:

- `FILE_ONLY`
- `PAGEABLE_HOST`
- `PINNED_HOST`
- `GPU_RESIDENT`
- `IN_FLIGHT`
- `EVICTING`
- `INVALID`

Required invariants:

1. An expert is never visible as resident before its bytes and metadata have passed validation.
2. An in-flight transfer cannot be evicted or reused until its completion fence/state is observed.
3. A slot has exactly one owner; a generation counter prevents stale references after reuse.
4. Eviction removes the residency mapping before reusing storage.
5. A failed promotion falls back to the next valid tier without corrupting the source index.
6. Budget accounting is updated atomically with every state transition.
7. The file source remains immutable; cache writeback is not part of this design.

### 3.4 Replacement policy: profile plus measured recency

The 40×256 profile demonstrates the value of a compact ranking table, but a static ranking is not a cache policy. A future policy should combine:

- a precomputed prior/ranking;
- runtime access frequency;
- recency / last-use epoch;
- transfer cost and bytes;
- per-tier budget and reserve;
- optional pinning for currently active experts.

Do not adopt plain LRU, a fixed “top N” cache, or Strata's CUDA-specific policy without an A/B measurement on the target runtime. Keep admission and eviction deterministic for reproducible tests.

### 3.5 Minimal telemetry contract

For each tier and each phase (prefill/decode), report:

- capacity, current resident bytes, peak resident bytes;
- hits, misses, promotions, demotions, evictions;
- bytes requested, bytes transferred/read;
- median and p95 wait latency;
- failed allocations and fallback count;
- file major/minor faults where the host OS exposes them;
- checksum/parity status.

This is the most directly reusable lesson: the MSI report could explain the 6.34 tok/s decode rate because it recorded expert cache size, host residency, and file-read activity. Future LLM.asm work should make those observations first-class rather than infer memory placement from total RSS.

## 4. What to learn from the alesha-pro/Strata fork

The fork is an independent, hardware-focused project; its README explicitly says its changes are not guaranteed to be upstreamed. Pin it for each experiment and do not treat `main` as a stable release identifier.

References:

- [alesha-pro/Strata](https://github.com/alesha-pro/Strata)
- [fork README and build recipe](https://github.com/alesha-pro/Strata/blob/main/README.md)
- [Qwen4 model pack](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)

The follow-up pin is `ead3842d1a8f8020e54ddaa24da26d77bce071ca` (2026-12-07). Compared with the original MSI commit `6328e2f1...`, GitHub reports 12 commits ahead, 0 behind, and changes in eight files. The relevant code areas include CUDA expert kernels, native IQ kernels, fused MoE prefill, prefill, and generation.

Fork features worth measuring, not assuming:

- native GSQ-RCO IQ2/IQ3 down-projection paths in prefill and expert execution;
- Ampere `sm_86` kernel paths with high-SM defaults gated at 68 SMs;
- prefill scheduling and expert-cache behavior;
- DFlash 2 drafting and the selector pack (`dflash2-q4_0-sel4.pack`, about 213 MiB);
- optional prefill-head aliasing when DFlash 2 is active.

The MSI RTX 3050 Laptop is also `sm_86`, but has 20 SM and only 4 GiB VRAM. The fork's headline throughput is measured on 24 GiB RTX 3090 cards; its 8–12 GiB low-VRAM examples are still larger than this MSI. Do not copy the 3090 configuration or assume that a 213 MiB selector pack represents the drafter's entire VRAM cost. The fork README requires CUDA 12.8+ and a q4_lite build; the MSI Toolkit 13.4.92 satisfies the stated toolkit floor, but build and runtime compatibility must still be verified.

Do not load the optional control vector or vision projector in the performance comparison. They change behavior or workload and are not needed to measure expert residency. Do not call `--spec 2` “DFlash 2”: in the original run it produced zero accepted drafts. The pinned source's generic `generate.cpp` documents `--spec` as the MTP verify window and documents `--draft dflash2` as an opt-in CUDA/HIP drafter for Qwen3.8-Flash-Next; the fork README separately advertises DFlash 2 with Qwen4. This discrepancy is an explicit compatibility gate: do not assume the Qwen3.8 path or its CLI options work with this Qwen4 pack. Verify the Qwen4-specific route and startup diagnostics before proposing any DFlash2 run.

## 5. Controlled follow-up experiment on the MSI

### 5.1 Objective

Determine whether the fork's native IQ3_XXS kernels and residency/prefill changes improve Qwen4-35B-A3B on the same 4 GiB RTX 3050, without sacrificing response correctness, clean stop behavior, or memory safety. DFlash2 is not part of the initial experiment: it remains a separate, conditional feasibility investigation until the pinned source proves a Qwen4-compatible drafter route.

### 5.2 Freeze inputs

Reuse the existing local files; do not redownload or regenerate them unless a checksum fails:

- IQ3_XXS shard and trunk40 with the SHA-256 values in §2.2;
- IQ4_NL PLE with the SHA-256 in §2.2;
- identical 40×256 expert profile;
- identical tokenizer, 49-token prompt, reasoning-off template, greedy decoding, four workers, CPU affinity 4–7, and `--prefill 128`.

Before each arm, record SHA-256 for all inputs and the engine binary. Save the exact command, stdout/stderr, exit status, environment, CPU affinity, and GPU state.

### 5.3 Arms

| Arm | Engine | Drafting | Purpose |
|---|---|---|---|
| A | Original Strata commit `6328e2f1...` | Existing `--spec 2` behavior | Reproducible reference |
| B | Fork `ead3842d...` | DFlash 2 disabled | Isolate kernel, prefill, and cache changes |
| C (conditional, not scheduled) | Same fork pin | Only a Qwen4-validated DFlash2 route | Do not run unless source/config inspection proves that this exact Qwen4 pack is supported and the CLI exposes the corresponding route |

Keep the optional control vector and vision path disabled in A/B. Keep model quantization, PLE, profile, prompt, context, output cap, and CPU settings unchanged. For arm B, first verify that the fork accepts the original direct-run arguments; do not silently substitute a different server config. Arm C is blocked until a Qwen4-specific source/config path is identified and its selector/pack format, draft model compatibility, and fallback semantics are verified. The current generic CLI comments are not sufficient evidence for Qwen4 DFlash2 support; do not guess a flag.

### 5.4 Build and compatibility gate

The pinned fork's README build recipe was checked directly at `ead3842d...`; the command below matches its documented `engine` source directory, `strata` target, CUDA architecture, q4_lite geometry, and 64-row window setting. The engine CMake project reports version `0.1.75.2` (this is not the desktop app/runtime release version).

```bash
git clone https://github.com/alesha-pro/Strata.git ~/Strata-fork
git -C ~/Strata-fork checkout ead3842d1a8f8020e54ddaa24da26d77bce071ca

cmake -S ~/Strata-fork/engine -B ~/Strata-fork/build-msi-sm86 \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64

cmake --build ~/Strata-fork/build-msi-sm86 --target strata -j 4
```

This is a proposed build, not a claim that it has already passed. Record CMake's detected CUDA toolkit, compiler, architecture, and final binary SHA. Check the binary's `--help` and compare its accepted options with arm A before running the model. Do not change the original checkout or overwrite the original binary.

### 5.5 Measurement protocol

1. Run one warm-up per engine arm; exclude warm-ups.
2. Use the original 49-token prompt at context 512 and a fixed 256-token prompt at context 512. Preserve tokenized prompt files and their SHA-256.
3. Run five paired measurements per prompt, alternating order (A-B, B-A, A-B, B-A, A-B) to reduce thermal/order bias. Use the same 320-token output cap and greedy settings.
4. Repeat the best pair once after a cool-down if thermal throttling or background load is detected.
5. Only after A/B completes, check free VRAM after model/cache placement. A future arm C is allowed only if (i) the pinned source/config proves this exact Qwen4 model and pack are supported, (ii) at least 512 MiB remains before drafter allocation, and (iii) the engine's configured reserve is respected. If any condition fails, mark DFlash2 **unsupported or not feasible for this experiment**; do not lower safety reserves just to force a run.
6. If a valid DFlash2 arm is later authorized, record proposed tokens, accepted tokens, acceptance rate, verify rounds, fallback events, and actual drafter memory. A loaded pack alone is not evidence of useful speculative acceleration.

Estimated MSI time: build 10–30 minutes depending on compiler/cache; warm-up plus A/B campaign about 15–30 minutes; optional DFlash 2 arm another 10–20 minutes. Check the build log after 10 minutes and the experiment state/log after each five-pair block. These are planning estimates, not measured durations.

### 5.6 Required measurements

Capture per run:

- prefill tok/s, decode tok/s, TTFT, wall time, actual generated tokens;
- first-token and per-token latency if available;
- answer text and token IDs, EOS / `<|im_end|>` position, tokens emitted after turn-end;
- peak VRAM and free VRAM after model placement;
- process RSS, pinned host bytes, `MemAvailable`, swap use;
- GPU expert slots and pinned-host expert bytes;
- streamed expert count, DMA count, CPU fallback count;
- file read / `pread` bytes and calls, major/minor faults if available;
- expert-cache hit/miss/eviction and fetch-wait latency;
- binary and input SHA-256.

Report median and interquartile range across the five paired runs, not the best single run. Keep prefill and decode separate. Do not merge phase-specific memory counters into one total unless timestamps prove they are simultaneous.

### 5.7 Pass/fail gates

- **Build:** exact fork pin builds for sm_86 and starts without unsupported-kernel or architecture errors.
- **Memory safety:** no OOM, no uncontrolled swap growth, no reserve violation, no stale expert-slot reuse.
- **Parity:** deterministic greedy output remains semantically equivalent on the fixed prompt; record token-level differences rather than silently accepting them.
- **Termination:** generation stops at the expected turn-end token; no text after `<|im_end|>`.
- **Performance:** compare paired medians and dispersion. Claim a speedup only if the paired difference is positive and the confidence interval excludes zero.
- **DFlash 2 (conditional follow-up only):** first prove Qwen4 model/pack compatibility from the pinned implementation; only then require the drafter to be confirmed active, accepted-token statistics to be non-zero, and end-to-end decode to improve without correctness or memory regressions. If compatibility cannot be established, report it as unverified and do not run it.

## 6. Follow-up boundary for llm.asm

No Strata source, CUDA kernel, C++ runtime, model packer, or server code is copied into phases 01–03. If the experiment validates a generally useful idea, the next llm.asm change must be a separate, small NASM-only proposal with:

- a fixed binary descriptor format;
- a pure-NASM residency-map/state-transition implementation;
- synthetic tests for capacity, eviction, generation counters, and failed promotions;
- parity and bounds checks;
- no new runtime dependency;
- no changes to the existing Qwen3 AVX2/VNNI path unless separately benchmarked.

Until then, this document is a research contract and a reproducible experiment plan, not an implementation claim.
