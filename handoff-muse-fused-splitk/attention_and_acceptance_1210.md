# Attention gaps and the verify-step question (2026-12-10 evening)

Follow-up to the trace `muse-prof/shahnameh_full_run_full_90_TLX_2_explicit_full_rebase_plus_comments`.

## Acceptance: no gap

Single profiled Shahnameh requests (temperature 1, top_k 64, model defaults) needed 744-806 verify steps on TLX
builds vs 672 on the baseline. A controlled A/B says this is sampling noise:

- Driver `scripts/accept/accept_ab.sh OUT config...` (TP8 server per config, no profiler) + `client.py` (24 prompts
  greedy, the same 24 sampled twice, Shahnameh small / medium; 512 new tokens; accept = completion / spec_verify_ct).
- Results `muse-prof/accept_ab_1210/{baseline,alltlx}.json`:

| mean accept length | baseline (FlyDSL MoE, no TLX) | all-TLX | paired diff, 95% CI |
|---|---|---|---|
| greedy, 26 prompts | 3.800 | 3.806 | +0.005 +- 0.110 |
| sampled, 50 requests | 3.626 | 3.564 | -0.061 +- 0.102 |

Per-request accept length has sd ~0.59, so a single request says nothing at the 20% level. Other configs are defined
in the driver for a flag bisect (`alltlx_flydslmoe`, `alltlx_nospec`, `alltlx_noattn`, `alltlx_nogemm`) if ever needed.

Gotcha: `AutoTokenizer.from_pretrained("meta-models/...")` without `HF_HUB_OFFLINE=1` fetched a newer Hub revision
(a604fa75, tokenizer files only) and moved `refs/main` to it, so the next server found no weights. Restored to
0fb02478; the client now loads the local snapshot offline.

## Extend (`muse_extend_tlx`): pick-first denominator, swizzle rejected

- **Kept (worktree, uncommitted):** the softmax denominator takes any row of the ones @ P MFMA (`tl.reduce(lt, 0,
  _first)`) instead of a max over 32 bitwise-equal rows. Interior loop 295 -> 278 instructions per tile (v_max
  50 -> 37); output bitwise equal to before (`tlx_ports/attention/swz/bitwise.py`, 5 cases incl. window 2047).
  Clean GPU timing vs the old kernel: 2-4% faster at prefix 0, 2% at 16K, 1.3% at 128K.
- **Rejected:** swizzled K/V LDS (post8 honours `swizzled_shared` in `local_alloc`, triton-ext #199).
  swizzled_shared(16, 2, 4) cuts LDS bank-conflict cycles 6.05e8 -> 1.51e8 (= FlyDSL) and LDS wait 2.0e8 -> 0.9e8
  (rocprofv3, venv build; `/opt/rocm` rocprofv3 fails on the venv HSA), but adds 16 ds_bpermute per tile and is no
  faster. perPhase 1 does not reduce conflicts.
- **Rejected:** int32 page offsets (no `.to(int64)`): no gain.
- **Measured bound:** removing the page-table gathers entirely (identity table) saves 4-5% at prefix 0-16K, 0.5% at
  128K: the remaining per-lane page handling matters for short prompts only.
- **Now vs FlyDSL (one GPU, clean):** 1.05-1.06x at prefix 0 and 128K, 1.08-1.12x at 16K.
- `test_extend_tlx.py`: the window-2047 case reports FAIL against the Gluon kernel (9.6e-3) before and after; TLX is
  closer to the FP32 reference than Gluon there (2.01e-2 vs 2.23e-2).

## Verify: fused reduce + norm + gate needs an upstream hook

The TLX path pays a separate `_rms_norm_gate_fwd` launch (~100 us per step, ~0.8%) because it cannot hand its split
partials to the model's deferred `verify_reduce_norm_gate`. Prototype `tlx_ports/attention/vfuse/reduce_tlx2.py`
reads the TLX layout (Mid [seq, kv_head, split, qpos*8+head, 64], Lse log2) and applies the norm / weight / gate;
its merge is bitwise equal to the TLX reduce. Wiring it needs a partition-only option on `tlx_paged_attn_decode.py`,
which must stay byte-identical to #51303's copy (review item 5), and the TLX reduce's own norm-gate has no norm
weight. Next: add `return partials` (or a norm weight) to fbtriton `paged_attn` decode upstream, re-sync, then wire
`muse_verify_tlx(defer_reduce=...)` + a `TlxVerifyPartials` state in `verify_reduce_norm_gate.py`.
