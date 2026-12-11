#!/bin/bash
# collectives_supported() under triton-utlx-rocm 3.9.0.post7 (before triton-lang/triton-ext#201), loaded from the
# wheel extracted in /tmp/utlx-post7.cIqw/site ahead of the installed post8. Expect: plugin from the post7 dir,
# collectives_supported: False. Uses GPU 1 (compile only, no launch).
W=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
SP=$W/sglang-utlx39-venv/lib64/python3.12/site-packages
P7=/tmp/utlx-post7.cIqw/site
cd /tmp && TRITON_CACHE_DIR=$(mktemp -d) HIP_VISIBLE_DEVICES=1 $W/sglang-utlx39-venv/bin/python -I -S -c "
import sys; sys.path[:0] = ['$P7', '$W/sglang-muse-utlx39/python', '$W/aiter-utlx39', '$SP']
import torch, _utlx_autoregister, utlx_plugin
print('uTLX plugin from:', utlx_plugin.__file__)
from sglang.kernels.jit.utils import tlx_runtime
from sglang.kernels.ops.communication import tlx
print('volatile_spin_loops_kept:', tlx_runtime.volatile_spin_loops_kept())
print('collectives_supported:', tlx.collectives_supported(torch.device('cuda', 0)))
" 2>&1 | grep -v -i "warn\|\[aiter\]"
