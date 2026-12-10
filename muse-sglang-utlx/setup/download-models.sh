#!/usr/bin/env bash
# Download the BF16 Muse Spark Open checkpoint (1644 GB, 65 shards) and the DFlash2 draft (9.8 GB) into the Hugging Face
# cache (~/.cache/huggingface/hub), with the hf CLI of the server venv. Resumable; the server can't start until both
# are complete. Needs a Hugging Face login with access to meta-models (`hf auth login`, or HF_TOKEN).
# (The bundle's download_models.sh does the same from the old FlyDSL venv, which reproduce-env.sh doesn't build.)
#
#   setup/download-models.sh          uses MUSE_ROOT / BUNDLE from ../env.sh
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=../env.sh
source "$(dirname "$0")/../env.sh"
export HTTPS_PROXY=${HTTPS_PROXY:-http://fwdproxy:8080} HTTP_PROXY=${HTTP_PROXY:-http://fwdproxy:8080}
HF="$BUNDLE/sglang-utlx39-venv/bin/hf"

"$HF" download RadixArk/Muse-Spark-Open-DFlash2
"$HF" download meta-models/Muse-Spark-Open-816B-A42B --max-workers 16

snap=$(ls -d ~/.cache/huggingface/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots/*/)
shards=$(find "$snap" -maxdepth 1 -name '*.safetensors' | wc -l)
echo "base model shards: $shards/65"
[[ $shards -eq 65 ]]
ls ~/.cache/huggingface/hub/models--RadixArk--Muse-Spark-Open-DFlash2/snapshots/*/model.safetensors
