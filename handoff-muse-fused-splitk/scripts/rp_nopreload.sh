#!/usr/bin/env bash
# rocprofv3 without LD_PRELOAD (rocprofiler-sdk's libLLVM would interpose libtriton's LLVM symbols and crash):
# rocprofv3 sets up the env, then the app runs with the tool registered via ROCP_TOOL_LIBRARIES (core-wheel copies, the
# ones the HIP runtime's rocprofiler-register resolves).   rp_nopreload.sh [rocprofv3 opts] -- app args
P=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x/sglang-utlx39-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib
args=(); while [[ $# -gt 0 && $1 != -- ]]; do args+=("$1"); shift; done; shift
exec rocprofv3 "${args[@]}" -- env -u LD_PRELOAD -u ROCPROFILER_REGISTER_LIBRARY \
  ROCP_TOOL_LIBRARIES="$P/rocprofiler-sdk/librocprofiler-sdk-tool.so.1" "$@"
