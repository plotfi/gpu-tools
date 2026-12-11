# gpu-tools
A dumping ground for scripts and tools

## Contents

- [`muse-sglang-utlx/`](muse-sglang-utlx/): reproduce the SGLang + uTLX environment for Muse Spark Open on 8x MI355X, serve it with or without the TLX kernels, and benchmark/trace it with a long-prompt (Shahnameh) workload.
- [`muse-sglang-utlx/tlx_perf_notes/`](muse-sglang-utlx/tlx_perf_notes/): TLX vs Triton / FlyDSL / aiter performance notes for the Muse Spark kernels on MI355X, with the open items (`TODO.md`) and a megakernel assessment.
- [`pygcn/`](pygcn/): write AMD GPU (GCN/CDNA) assembly kernels in Python, one call = one instruction.
