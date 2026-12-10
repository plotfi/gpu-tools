#!/usr/bin/env python3
"""Map every traced kernel to candidate tlx.ops replacements (facebookexperimental/triton,
third_party/tlx/ops) for MI355X / gfx950, and write a full table grouped by backend.

  tlx_candidates.py <kernels-all-ranks.csv from merge_ranks.py> [--out-prefix PATH]

Writes <prefix>.md and <prefix>.csv. Rules reflect tlx.ops on main @ d506510 (2026-11-10):
gfx950 implementations exist for mm, addmm, bmm, grouped_gemm, moe, flash_attn (HEAD_DIM 64/128),
flash_attn_varlen (HEAD_DIM 128, fwd), mm_mxfp8, grouped_gemm_mxfp8, flash_attn_mxfp8 and
tlx.language ops amd_pa_decode; norm / rmsnorm_cat / swiglu_ffn / int4_embedding are NVIDIA-only.
"""
import argparse
import csv
import os
import re

GH = "https://github.com/facebookexperimental/triton/blob/main/third_party/tlx"
SRC = {
    "tlx.ops.moe": f"{GH}/ops/kernels/moe/gfx950.py",
    "tlx.ops.mm": f"{GH}/ops/kernels/mm/gfx950.py",
    "tlx.ops.grouped_gemm": f"{GH}/ops/kernels/grouped_gemm/gfx950.py",
    "amd_pa_decode": f"{GH}/language/tlx/ops/amd_pa_decode.py",
    "tlx.ops.flash_attn_varlen": f"{GH}/ops/kernels/flash_attn_varlen/gfx950.py",
    "tlx.ops.norm (sm100 only)": f"{GH}/ops/kernels/norm/sm100.py",
    "tlx.ops.swiglu_ffn (sm90 only)": f"{GH}/ops/kernels/swiglu_ffn/sm90.py",
}

DROP_IN = "Drop-in: same math, tuned for this model"
API_EQ = "API-equivalent: rewire call site"
ABSORBED = "Absorbed into a fused tlx.ops call"
PARTIAL = "Partial: needs config or layout change"
PORT = "Port candidate: tlx.ops impl exists for NVIDIA only"
NONE = "No tlx.ops equivalent"

MOE_NOTE = ("tlx.ops.moe(x, topk_weights, topk_ids, w13, w2, expert_start=...) fuses gate_up GEMM + SiLU-gate + down "
            "GEMM + weighted combine. Its gfx950 shape suite is literally Muse-Spark-Open-816B-A42B at TP8/EP8 "
            "(K=I=H=4096, 256 experts, 32 local, top-8), incl. decode/DFLASH-verify T=4..18 and prefill to 16k.")
MM_NOTE = ("tlx.ops.mm(a, b) bf16 (M,K)@(K,N), either operand column-major. gfx950 suite 'gfx950_4' covers Muse Spark "
           "dense projections (N,K) in {(2304,8192),(8192,1024),(4096,8192),(8192,4096)} at M in {1,27,1920,3840}. "
           "Check the actual (M,N,K) of this launch against that suite.")
PA_NOTE = ("amd_pa_decode: paged split-K decode tuned for HEAD_DIM 64 / GQA group 8 (this model). Blockers: needs "
           "query_length 1..4 and qlen*group <= 64, but DFLASH verify runs 9 query tokens "
           "(--speculative-num-draft-tokens 8); needs AITER packed 5-D KV cache, while SGLang writes the flash layout "
           "(reshape_and_cache_flash). Page size 16 is supported.")
NORM_NOTE = ("tlx.ops has rmsnorm/layernorm (norm/sm100.py) and rmsnorm_cat (sm90) but no gfx950 build; use as a "
             "porting reference. tlx.ops.moe's post_norm_weight can fold an RMSNorm on the expert output if that "
             "is where this norm sits.")

RULES = [  # (regex on kernel name, tlx candidate, fit, note)
    (r"muse_moe_(gate_up|down)_mfma_flydsl|muse_moe_splitk_silu_flydsl", "tlx.ops.moe", DROP_IN, MOE_NOTE),
    (r"muse_moe_finalize_vector_flydsl", "tlx.ops.moe", ABSORBED, "Weighted top-k combine is inside tlx.ops.moe."),
    (r"_align_small_kernel|_map_local_ids_kernel|moe_align_block_size|moe_sum|moe_sort",
     "tlx.ops.moe", ABSORBED,
     "Token-to-expert alignment/sorting for the FlyDSL path; tlx.ops.moe consumes topk_ids directly "
     "(graph-capturable, no host reads)."),
    (r"fused_muse_spark_routing_kernel", "(keep)", NONE,
     "Produces topk_weights/topk_ids, which are exactly tlx.ops.moe's inputs; no tlx.ops routing op."),
    (r"_router_partial_kernel|_router_reduce_kernel", "tlx.ops.mm (maybe)", PARTIAL,
     "Split-K router GEMV (hidden -> 256 expert logits). Expressible as tlx.ops.mm with tiny M; not in its "
     "tuned suite, so benchmark before switching."),
    (r"^Cijk_", "tlx.ops.mm", API_EQ, MM_NOTE + " Currently hipBLASLt via aten::mm / aiter tuned_gemm."),
    (r"_gemm_a16_w16_kernel", "tlx.ops.mm", API_EQ, MM_NOTE + " Currently aiter Triton gemm_a16w16."),
    (r"bf16gemm_fp32bf16_tn_.*splitk", "tlx.ops.mm", API_EQ, MM_NOTE + " Currently aiter asm split-K GEMM."),
    (r"^hgemm_bf16_", "tlx.ops.mm", API_EQ, MM_NOTE + " Currently FlyDSL split-K hgemm."),
    (r"kernel_unified_attention_(2d|3d)|reduce_segments", "amd_pa_decode", PARTIAL, PA_NOTE),
    (r"^_fwd_kernel$", "tlx.ops.flash_attn_varlen", PARTIAL,
     "Extend/prefill attention (Triton). tlx.ops.flash_attn_varlen on gfx950 accepts HEAD_DIM 128 only "
     "(this kernel's IR uses 128-wide tiles, likely the DFlash draft model) and takes packed contiguous K/V, "
     "whereas extend attention reads a paged prefix. Needs a gather or a paged variant."),
    (r"cross_device_reduce|allgather_vec|rcclGenericKernel|nccl|all_reduce", "(none)", NONE,
     "Cross-GPU communication. Only gains: fuse the allreduce into the producer GEMM epilogue, or overlap it."),
    (r"_fused_norm_residual|_rms_norm_gate_fwd|_qk_norm_kernel|layer_norm_kernel|rmsnorm|_fused_norm_rope|"
     r"_table_qk_norm_rope", "tlx.ops.norm (sm100 only)", PORT, NORM_NOTE),
    (r"act_and_mul|silu_and_mul", "tlx.ops.swiglu_ffn (sm90 only)", PORT,
     "Dense SiLU-gated MLP activation (draft model). tlx.ops.swiglu_ffn fuses norm+FFN but is sm90-only."),
    (r"rotary_embedding", "(none)", NONE, "No tlx.ops RoPE; candidate to fuse into QK-norm or attention."),
    (r"reshape_and_cache|store_kvcache|set_kv_buffer|kv_indices|alloc_extend|req_to_token|page_table|"
     r"swa_pages|compute_position|_get_last_loc|copy_all_layer_kv", "(none)", NONE,
     "KV-cache and page-table bookkeeping; no tlx.ops equivalent."),
    (r"speculative_sampling|dflash|_selector_walk|softcap|argmax", "(none)", NONE,
     "Speculative-decoding / sampling glue; no tlx.ops equivalent."),
    (r"_vocab_parallel_embedding", "(none)", NONE, "Embedding lookup; tlx.ops.int4_embedding is int4 and sm90-only."),
    (r"^triton_(poi|red|per)_", "(none)", NONE, "torch.compile / inductor-generated fusion."),
    (r"Memcpy|Memset|__amd_rocclr", "(n/a)", NONE, "Runtime copy/fill."),
    (r"_small_copy_kernel", "(none)", NONE, "Small tensor copy glue."),
    (r"softmax_warp_forward", "tlx.ops.norm (sm100 only)", PORT,
     "Sampling softmax. tlx.ops has softmax in norm/_softmax.py for sm100 only."),
]


def classify(name):
    for rx, cand, fit, note in RULES:
        if re.search(rx, name):
            return cand, fit, note
    if name.startswith("void at::native") or "at::native::" in name or "rocprim::" in name:
        return "(none)", NONE, "PyTorch ATen op (elementwise/topk/sort/scan/copy); fuse away rather than replace."
    return "(none)", NONE, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged_csv")
    ap.add_argument("--out-prefix", help="default: <csv dir>/tlx_candidates")
    ap.add_argument("--width", type=int, default=90, help="kernel-name truncation in the Markdown table")
    args = ap.parse_args()

    with open(args.merged_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    nranks = max(len([c for c in rows[0] if re.fullmatch(r"TP\d+_ms", c)]), 1)
    for r in rows:
        r["tlx_candidate"], r["fit"], r["notes"] = classify(r["kernel"])
        r["tlx_source"] = SRC.get(r["tlx_candidate"].replace(" (maybe)", ""), "")

    backend_time = {}
    for r in rows:
        backend_time[r["backend"]] = backend_time.get(r["backend"], 0.0) + float(r["pct"])
    rows.sort(key=lambda r: (-backend_time[r["backend"]], -float(r["pct"])))

    prefix = args.out_prefix or os.path.join(os.path.dirname(os.path.abspath(args.merged_csv)), "tlx_candidates")
    cols = ["backend", "kernel", "pct", "ms_per_rank", "calls", "avg_us", "defined_at", "tlx_candidate", "fit",
            "tlx_source", "notes", "rank_by_time"]
    with open(prefix + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def cell(s):
        return str(s).replace("|", "\\|")

    by_fit = {}
    for r in rows:
        by_fit[r["fit"]] = by_fit.get(r["fit"], 0.0) + float(r["pct"])
    with open(prefix + ".md", "w") as fh:
        fh.write("# Muse-Spark-Open-816B-A42B on MI355X: kernels vs tlx.ops replacements\n\n")
        fh.write(f"Source trace: `{os.path.dirname(os.path.abspath(args.merged_csv))}` "
                 f"({len(rows)} distinct kernels, {nranks} ranks). tlx.ops: facebookexperimental/triton main "
                 "@ d506510 (2026-11-10).\n\n")
        fh.write("## GPU time by replacement fit\n\n| Fit | % GPU time |\n|---|---|\n")
        for fit, pct in sorted(by_fit.items(), key=lambda kv: -kv[1]):
            fh.write(f"| {fit} | {pct:.1f}% |\n")
        fh.write("\n## tlx.ops sources\n\n")
        for k, v in SRC.items():
            fh.write(f"- `{k}`: {v}\n")
        fh.write("\n## Backend totals\n\n| Backend | Kernels | % GPU time |\n|---|---|---|\n")
        for b, pct in sorted(backend_time.items(), key=lambda kv: -kv[1]):
            fh.write(f"| {b} | {sum(1 for r in rows if r['backend'] == b)} | {pct:.1f}% |\n")
        current = None
        for r in rows:
            if r["backend"] != current:
                current = r["backend"]
                fh.write(f"\n## {current} ({backend_time[current]:.1f}% of GPU time)\n\n")
                fh.write("| # | % GPU | ms/GPU | Calls | Avg µs | Kernel | Defined at | tlx.ops candidate | Fit | Notes |\n")
                fh.write("|---|---|---|---|---|---|---|---|---|---|\n")
            name = r["kernel"] if len(r["kernel"]) <= args.width else r["kernel"][:args.width - 3] + "..."
            fh.write(f"| {r['rank_by_time']} | {float(r['pct']):.2f} | {float(r['ms_per_rank']):.1f} | {r['calls']} | "
                     f"{float(r['avg_us']):.1f} | `{cell(name)}` | {cell(r['defined_at'])} | "
                     f"{cell(r['tlx_candidate'])} | {cell(r['fit'])} | {cell(r['notes'])} |\n")
    print(f"wrote {prefix}.md and {prefix}.csv")
    for fit, pct in sorted(by_fit.items(), key=lambda kv: -kv[1]):
        print(f"  {pct:5.1f}%  {fit}")


if __name__ == "__main__":
    main()
