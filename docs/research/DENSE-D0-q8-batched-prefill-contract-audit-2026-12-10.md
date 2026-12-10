# DENSE D0 — Q8_0 batched-prefill contract audit

Date: 2026-12-10

Status: source audit only. No kernel changes, no benchmark claims, and no MSI validation.

## Audited baseline

This audit is pinned to `integration/qwen3-batched-prefill-avx-vnni-2026-12-03`. It must not be interpreted as a statement that the branch is identical to every later experimental branch. The current repository default branch is an ancestor of this integration line; the integration branch is 261 commits ahead of `main` and 0 behind in the GitHub compare performed for this audit.

Relevant source:
- `shared/matmul.asm`
- `shared/transformer.asm`
- `shared/constants.inc`
- `01-qwen3-inference/main.asm`
- root `Makefile`

## Existing call graph and fallback

- `transformer_prefill` selects `transformer_forward_batch` when `PREFILL_BATCHED` is enabled, batch size is at least 2, the batch buffer exists, and Q4 layer/embed paths are not active.
- Chunks are bounded by `PREFILL_BATCH_MAX`; only the final chunk requests logits.
- If the batched preconditions are not met, `transformer_prefill` falls back to repeated `transformer_forward` calls.
- `bb_matmul` quantizes each token's source activation into its batch slot and invokes the row-range matmul over the full output-row range.
- `matmul_q8_0_batch_range` is row-outer/token-inner: for a given weight row it visits every token before advancing to the next weight row. This is the existing weight-row reuse baseline and must be measured, not assumed to be absent.
- The AVX-512 VNNI batched kernel is a distinct optional path (`matmul_q8_0_vnni_range`, guarded by `HAVE_VNNI`, with ZMM registers and `matmul_detect_vnni`). It is not the same ISA path as the 256-bit AVX-VNNI capability used by the CPU host. Keep their dispatch and feature names distinct.

## Q8_0 storage contract observed in matmul

The matmul source has two row-layout branches selected by `g_fp16_scales`:

| Variant | Scale storage | Row stride in bytes | Scale pointer |
|---|---|---|---|
| Q8_0 v1 | FP32 scales | `K + (K >> 3)` | `row + K` |
| Q8_0 v2 | FP16 scales | `K + (K >> 4)` | `row + K` |

The kernel processes 32-value Q8 blocks; the tested Q8 width is constrained by the Makefile to positive multiples of 32. The scalar/range kernel computes `K_128 = K & -128` and contains residual handling; do not infer that every batched/ISA specialization accepts arbitrary K merely because the single-row path has a tail. D0 must record the exact preconditions of each selected kernel and test the supported domain explicitly.

The batched path uses:
- `q8b_xq`: token-major quantized activation slots, stride `Q8B_XQ_STRIDE`.
- `q8b_xs`: token-major activation scales, stride `Q8B_XS_STRIDE`.
- Optional VNNI auxiliaries `q8b_nc` and `q8b_sx`.
- `q8b_n`: active token count.
- `q8b_out_stride`: byte distance between token output vectors.
- Output address for token b and row r: `out + b*q8b_out_stride + r*4`.

Do not change these layouts or global-buffer ownership in D1 without an explicit ABI migration and concurrency review.

## D0 baseline matrix to capture

Before a new kernel is proposed, collect a reproducible baseline for:

1. T=1 decode using the existing single-token path.
2. T=2/4/8 and the currently supported batch sizes using the existing batched path.
3. Q8_0 v1 (FP32 scales) and v2 (FP16 scales).
4. All projection shapes used by the target model, including non-square M×K shapes.
5. Full and partial final chunks.
6. Single-thread and multi-thread row-range partitions, including empty/small partitions if supported by the worker pool.
7. AVX2 baseline and each separately dispatched optional ISA path; explicitly record whether 256-bit AVX-VNNI is selected, and separately whether AVX-512 VNNI is selected.

For every case, record source revision, compiler/assembler flags, runtime dispatch result, T, M, K, Q8 variant, thread count, output checksum/reference comparison, scratch size, and timing distribution. Use paired measurements; report confidence intervals. If an interval crosses zero, call the result inconclusive rather than a speedup.

## D0 correctness gates

- Compare batched results against the established token-by-token reference for the same inputs.
- Validate row-stride calculations for both scale formats.
- Validate output token stride and row-range offsets.
- Verify that worker partitions write disjoint output rows for every token.
- Verify partial final batches and the final-logits-only behavior.
- Record exact arithmetic semantics: integer dot accumulation, scale multiplication order, FP32 accumulation/reduction order, conversion points, NaN/Inf behavior, and the tolerance currently guaranteed by the project.
- Do not silently relax bit-exact tests. If an ISA path has a distinct permitted tolerance, state and test it separately.

## D1 entry criteria

D1 may begin only after D0 has a checked-in test matrix and baseline evidence. Since `matmul_q8_0_batch_range` already reuses each row across tokens, D1 must identify a measurable improvement over that implementation (e.g. tile/loop restructuring or improved reuse of packed activation data), not merely re-label the current loop as a new multi-token kernel.

Any candidate must:
- preserve the T=1 decode path and its overhead profile;
- preserve batched prefill and its fallback;
- preserve Q8_0 v1/v2;
- retain AVX2 as the required CPU baseline;
- retain safe runtime dispatch and the separately validated 256-bit AVX-VNNI path;
- keep AVX-512 VNNI optional and independently dispatched;
- prove actual reuse with counters/instrumentation, not source inspection alone;
- have bounded scratch and deterministic partition behavior.

## Explicit non-goals

No CUDA, no mandatory AVX-512, no new quantization format, no Q4/Q8 conversion, no KV-cache changes, no MoE work, no serving/continuous batching, and no replacement of the current prefill path.

## Related design

- Dense RFC: https://github.com/robertosantosx2/LEONES/blob/research/llmasm-dense-moe-rfcs-2026-12-09/docs/research/RFC-DENSE-01-llmasm-multitoken-dense-2026-12-09.md
