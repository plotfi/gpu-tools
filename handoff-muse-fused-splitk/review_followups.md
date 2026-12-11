# PR #55498 follow-ups (as of 2026-12-10)

Review: https://github.com/sgl-project/sglang/pull/55498#pullrequestreview-6285794096 (RolaoDenthu).
PR branch `plotfi/muse-fused-splitk-tlx` on `plotfi/sglang`, head `2fe1ec1ef8` (13 commits).
Worktree: `sglang-muse-setup/muse-sglang-mi355x/sglang-muse-utlx39`.

## Review items

| # | Item | Status |
|---|---|---|
| 1 | `aiter_backend.py` fails to import without uTLX | **Done**, `58dbc7874e`: `muse_extend_tlx` import guarded, flag requires it |
| 2 | Rebase onto main and follow the #52743 TLX layout | **Done**: rebase (vendored files moved, headers, provenance table, pre-commit exclude) plus `98463e9616` (`KernelBackend.TLX` registrations, `ops/communication/tlx.py` wrapper) |
| 3 | Stale `tlx_ops` imports hidden by `except Exception` | **Done**, `42e38abba5`. Paths fixed in the rebase. The four handlers and the `aiter_backend` extend guard now catch `ImportError` and re-raise unless `tlx_runtime.tlx_missing(e)` (the missing module is `triton.language.extra.tlx`), so a stale SGLang path raises instead of falling back. Test: `scripts/review/test_tlx_missing.py utlx|stale` |
| 4 | Remove the perf notes | **Done**, `9bed9245a6`. Moved (with the latest `TODO.md` edits and `megakernel_assessment.md`) to plotfi/gpu-tools `muse-sglang-utlx/tlx_perf_notes/`, PR plotfi/gpu-tools#3; the sglang PR description now points there |
| 5 | Reuse #51303's `tlx_paged_attn_decode.py` | **Done**, `f2248ae3dc` (byte-identical to #51303's copy at `6f4f919e0`; verify plans unchanged at 1-128 requests). Also `366bee8b44`: dropped the unused vendored `tlx_paged_attn_prefill.py` |
| 6a | Joint fused kernel's volatile spin loops on older uTLX | **Done**, `2fe1ec1ef8` (comment + regression test) and in the PR description; reply not yet posted. Not affected: both waits are *scalar* volatile loads, and stock ConvertToBufferOps rewrites only tensor loads, so the loops survive on stock triton-rocm 3.9 with no uTLX (TTGIR checked) and on post8. 84 tests ran on triton-rocm 3.9.0 + triton-utlx-rocm 3.9.0.post8; the 42 Triton-loop cases also pass with no uTLX. New test `test_joint_fused_waits_survive_compilation` fails if a wait becomes a tensor load. Also checked: the TLX all-reduce barrier survives everywhere (raw `DevicePtr` addresses defeat the pass) |
| 6b | SP collectives gate | **Done**, `2fe1ec1ef8`, and in the PR description. `communication/tlx.py:collectives_supported()` = gfx950 + TLX present + `tlx_runtime.volatile_spin_loops_kept()` (compile-only probe of the barrier pattern; a version string cannot identify source builds like rocm.Dockerfile's `e02b02f`). Gate in `sequence_parallel._make_tlx_workspace`, with a warning. Post8: on; no uTLX: off. Checked on a real pre-post8 build: with the triton-utlx-rocm 3.9.0.post7 wheel's plugin (extracted to `/tmp/utlx-post7.cIqw/site`, `scripts/review/gate_check_post7.sh`) the probe's loop is erased and the gate is off |

Nothing has been posted on the review thread yet.

## Upstream

- **fbtriton: upstream `CustomAllReduce.one_stage(..., inp=None)`.** It is the one functional local edit to a
  vendored file (`ops/communication/tlx_allreduce.py`, row in the `kernels/README.md` table). Once it lands, re-sync
  the copy and drop the edit from the table.
- **fbtriton#5744** (collectives, open): when it merges, re-sync `tlx_collectives_*.py` to the merged commit and drop
  "branch of #5744, not yet merged" from the provenance table and the file headers.
- **triton-ext#202** (zztbit, uTLX `local_gather` / `local_scatter` / `local_reshape`, layouts built outside a jit
  body): no effect on this PR. The communication kernels use none of it, and the attention / GEMM kernels only build
  `amd_mfma_layout` / `dot_operand_layout` inside jit bodies, which already works. Re-check on the next re-sync, in case
  upstream moves those into `constexpr_function` helpers. It does unblock vendoring `tlx.ops` `tpmoe_mxfp4`, a
  candidate for the MXFP4 expert path (CK, 3.0% in the 12/09 profile; TODO.md item 16).

## Local, not in the PR

Uncommitted in the worktree: spec-accept TLX wiring (`dflash_worker_v2.py`, `selector_accept_tlx.py`,
`topk_probs_tlx.py`), TLX RMSNorm (`layernorm/tlx.py`, `layers.py`), `environ.py` flags. Never commit: the shadow-debug code (`_splitk_shadow_debug.py`, hooks in
`qk_norm_rope_cache.py` / `router_pooler_topk.py`), `python/pyproject.toml`, the hipify `.hip` files.
Still to do for the spec accept: a server run with `SGLANG_USE_TLX_SPEC_ACCEPT=0` vs `1` comparing acceptance.

Test scripts used for the review fixes, in `handoff-muse-fused-splitk/scripts/review/`: `no_utlx_import.py` (run with `python -I -S`),
`test_tlx_ar_wrapper.py`, `test_tlx_comm_ag_rs.py`, `test_sp_paths_new.py`, `test_verify_tlx.py`.
